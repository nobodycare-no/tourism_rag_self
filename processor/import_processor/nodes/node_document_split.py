import json
import re
from pathlib import Path
from typing import Any

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from langchain_text_splitters import RecursiveCharacterTextSplitter


class NodeDocumentSplit(BaseNode):

    name = "node_document_split"

    def process(self, state: ImportGraphState):
        # print(self.name)

        # 统一换行格式
        content, file_title, cities = self._step1_get_inputs(state)

        # 按照标题切分
        sections, title_count, lines_count = self._step2_split_by_titles(content, file_title, cities)

        # for section in sections:
        #     print(section["content"])
        #     print("---------------------------------------------------------------------------------")
        # print("标题数量", title_count)
        # print("行数", lines_count)

        # 无标题兜底
        sections = self._step3_handle_no_title(content, sections, title_count, file_title, cities)

        # chunk精细化处理, 长切短合
        sections = self._step4_refine_chunks(sections)

        # for section in sections:
        #     print(section["content"])
        #     print(section.get("part", ""))
        #     print("---------------------------------------------------------------------")

        # 输出文档切分统计信息
        self._step5_print_stats(lines_count, sections)

        # 备份到本地
        self._step6_backup(state, sections)

        return {"chunks": sections}

    def _step1_get_inputs(self, state: ImportGraphState):
        file_title = state.get("file_title")

        if not file_title:
            raise StateFieldError(field_name="file_title", message="文件标题不能为空", expected_type=str)

        md_content = state.get("md_content")

        if not md_content:
            raise StateFieldError(field_name="md_content",message="文件内容不能为空", expected_type=str)

        md_content = md_content.replace("\r\n", "\n").replace("\r", "\n")

        cities = state.get("cities",[])

        return md_content, file_title, cities

    def _step2_split_by_titles(self, content: str, file_title: str, cities: list[str]):
        title_pattern = re.compile(r"^\s*#{1,6}\s+.+")

        lines = content.split("\n")
        in_code_block = False
        sections = []
        current_lines = []
        current_title = ""
        title_count = 0

        def _flush_section():
            if not current_lines:
                return
            sections.append({
                "title": current_title,
                "content": "\n".join(current_lines),
                "file_title": file_title,
                "cities": cities
            })

        for line in lines:
            stripped_line = line.strip()

            if stripped_line.startswith("```") or stripped_line.startswith("~~~"):
                in_code_block = not in_code_block
                current_lines.append(line)
                continue

            if (not in_code_block) and title_pattern.match(stripped_line):
                _flush_section()
                current_title = stripped_line
                current_lines = [current_title]
                title_count += 1
                self.logger.info(f"识别标题: {current_title}")
            else:
                current_lines.append(line)

        _flush_section()
        self.logger.info(f"文档粗切(按标题切分)完成, 共{len(sections)}个章节, 标题数量是{title_count}, 文本共有{len(lines)}行")
        return sections, title_count, len(lines)

    def _step3_handle_no_title(self, content: str, sections: list[dict[str, Any]], title_count: int, file_title: str, cities: list[str]):
        if title_count == 0:
            self.logger.warning(f"步骤3: 未识别到任何MD标题, 将全文作为单个章节处理, 文件: {file_title}")
            return [
                {
                    "title": "无标题",
                    "content": content,
                    "file_title": file_title,
                    "cities": cities
                }
            ]

        self.logger.debug(f"步骤3：检测到{title_count}个有效标题，无需兜底处理")
        return sections

    def _step4_refine_chunks(self, sections: list[dict[str, Any]]):
        refined_split = []
        # 切分过长章节并返回新列表
        for section in sections:
            refined_split.extend(self._split_long_section(section))
        self.logger.info(f"步骤4-1：超长章节切分完成，共生成{len(refined_split)}个初始子Chunk")

        # 合并过短章节
        final_sections = self._merge_short_sections(refined_split)
        self.logger.info(f"步骤4-2：过短章节合并完成，最终得到{len(final_sections)}个Chunk")

        # 为所有section添加父标题
        for sec in final_sections:
            if not sec.get("parent_title"):
                sec["parent_title"] = sec.get("title") or ''
        self.logger.debug(f"步骤4-3：父标题兜底完成，所有Chunk均包含parent_title字段")

        return final_sections


    def _split_long_section(self, section: dict[str, Any]):
        content = section.get("content", "")

        if len(content) <= self.config.max_content_length:
            return [section]

        title = section.get("title", "")
        prefix = f"{title}\n\n" if title else ""
        available_len = self.config.max_content_length - len(prefix)
        if available_len <= 0:
            self.logger.warning(f"章节标题过长, 无法切分{title[:20]}...")
            return [section]

        body = content
        if title and body.lstrip().startswith(title):
            body = body[body.find(title) + len(title):].lstrip()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size = available_len,
            chunk_overlap = 0,
            separators=["\n\n", "\n", "。", "！", "？", "；", ".", "!", "?", ";", " "]
        )

        sub_sections = []

        for index, chunk in enumerate(splitter.split_text(body), start = 1):
            text = chunk.strip()
            if not text:
                continue
            full_text = (prefix + text).strip()

            sub_sections.append({
                "title": f"{title}-{index}" if title else f"chunk-{index}",
                "content": full_text,
                "parent_title": title,
                "part": index,
                "file_title": section.get("file_title"),
                "cities": section.get("cities", [])
            })

        self.logger.debug(f"超长章节切分完成：{title} → 生成{len(sub_sections)}个子Chunk")
        return sub_sections

    def _merge_short_sections(self, sections: list[dict[str, Any]]):
        if not sections:
            self.logger.debug("待合并Chunk列表为空，直接返回")
            return []

        merged_sections = []
        current_chunk = None

        for section in sections:
            if current_chunk is None:
                current_chunk = section
                continue

            is_current_short = len(current_chunk.get("content")) < self.config.min_content_length
            is_same_parent = current_chunk.get("parent_title") == section.get("parent_title")
            has_parent = current_chunk.get("parent_title") and section.get("parent_title")

            if is_current_short and is_same_parent and has_parent:
                parent_title = section.get("parent_title")
                next_content = section.get("content")
                if next_content.startswith(parent_title):
                    next_content = next_content[len(parent_title):].lstrip()
                    current_chunk["content"] += "\n\n" + next_content

                    if "part" in section:
                        current_chunk["part"] = section["part"]
                    self.logger.debug(
                        f"合并短Chunk：{current_chunk.get('parent_title')} → 累计长度{len(current_chunk['content'])}")
            else:
                merged_sections.append(current_chunk)
                current_chunk = section

        if current_chunk is not None:
            merged_sections.append(current_chunk)

        self.logger.debug(f"短Chunk合并完成：原{len(sections)}个 → 合并后{len(merged_sections)}个")

        return merged_sections

    def _step5_print_stats(self, lines_count, sections):
        chunk_num = len(sections)
        # 输出核心统计信息：原始行数/最终Chunk数/首个Chunk预览
        self.logger.info("-" * 50 + " 文档切分统计信息 " + "-" * 50)
        self.logger.info(f"MD原始文本总行数：{lines_count}")
        self.logger.info(f"最终生成Chunk数量：{chunk_num}")

    def _step6_backup(self, state: ImportGraphState, sections: list[dict[str, Any]]):

        try:
            backup_path = rf"{state.get('output_dir')}\{state.get('file_title')}\{state.get('file_title')}_chunks.json"

            with open(Path(backup_path), "w", encoding="utf-8") as f_json:
                json.dump(
                    sections,
                    f_json,
                    ensure_ascii = False,
                    indent = 2
                )
            self.logger.info(f"步骤6：Chunk结果备份成功，备份文件路径：{backup_path}")
        except Exception as e:
            # 备份失败仅记录日志，不终止主流程
            self.logger.error(f"步骤6：Chunk结果备份失败，错误信息：{str(e)}", exc_info=False)


if __name__ == "__main__":
    node = NodeDocumentSplit()

    with open(r"D:\260525\phase5_prac\project\tourism_rag_self\processor\import_processor\input\成都交通指南.md", "r", encoding="utf-8") as f:
        md_content = f.read()


    init_state = {"md_content": md_content, "file_title": "成都交通指南", "output_dir": r"D:\260525\phase5_prac\project\tourism_rag_self\processor\import_processor\output", "cities": ["成都", "日本"]}

    res = node.process(init_state)

    print(res)






