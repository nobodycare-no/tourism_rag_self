from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import FileProcessingError, StateFieldError, ValidationError
from processor.import_processor.state import ImportGraphState

import shutil
from pathlib import Path
import re


class NodeEntry(BaseNode):

    name = "node_entry"

    @staticmethod
    def _parse_metadata(content: str) -> dict:
        """从 Markdown 的 ## 元数据 区块中提取键值对"""
        md = {}
        match = re.search(r'## 元数据\n(.*?)(?=\n## )', content, re.DOTALL)
        if match:
            for line in match.group(1).strip().split('\n'):
                m = re.match(r'- (.+?)[：:]\s*(.+)', line.strip())
                if m:
                    md[m.group(1).strip()] = m.group(2).strip()
        return md


    def process(self, state: ImportGraphState):

        import_file_path = state.get("import_file_path")

        if not import_file_path:
            raise StateFieldError(field_name="import_file_path", expected_type=str)

        file_path_obj = Path(import_file_path)
        if not file_path_obj.exists():
            raise FileProcessingError(message=f"文件{file_path_obj.name}不存在")

        file_suffix = file_path_obj.suffix
        file_title = file_path_obj.stem

        if file_suffix == ".pdf":
            return {
                "is_pdf_read_enabled": True,
                "pdf_path": import_file_path,
                "file_title": file_title,
            }

        elif file_suffix == ".md":
            output_dir = state.get("output_dir")
            if not output_dir:
                raise StateFieldError(field_name="output_dir", expected_type=str)

            # 将 md 文件及 images 目录从 input 复制到 output，与 PDF 流程的输出结构对齐
            output_doc_dir = Path(output_dir) / file_title
            output_doc_dir.mkdir(parents=True, exist_ok=True)

            # 复制 .md 文件
            dest_md = output_doc_dir / file_path_obj.name
            shutil.copy2(file_path_obj, dest_md)

            # 同步复制 images 目录（如果存在）
            src_images = file_path_obj.parent / "images"
            dest_images = output_doc_dir / "images"
            if src_images.exists():
                if dest_images.exists():
                    shutil.rmtree(dest_images)
                shutil.copytree(src_images, dest_images)

            with open(dest_md, "r", encoding="utf-8") as f:
                md_content = f.read()

            # 解析旅游元数据
            metadata = self._parse_metadata(md_content)
            cities_raw = metadata.get("城市", "") or metadata.get("目的地", "")
            cities = [c.strip() for c in re.split(r'[、，,]', cities_raw) if c.strip()] if cities_raw else []

            return {
                "is_md_read_enabled": True,
                "md_path": str(dest_md.absolute()),
                "file_title": file_title,
                "md_content": md_content,
                "cities": cities
            }

        else:
            raise ValidationError(message=f"该文件的后缀格式{file_suffix}不支持")

if __name__ == "__main__":
    node = NodeEntry()

    init_state = {"import_file_path": r"D:\260525\phase5_prac\project\tourism_rag_self\processor\import_processor\input\成都交通指南.md", 
    "input_dir": r"D:\260525\phase5_prac\project\tourism_rag_self\processor\import_processor\input",
    "output_dir": r"D:\260525\phase5_prac\project\tourism_rag_self\processor\import_processor\output"}

    res = node.process(init_state)

    print(res)