import base64
import os
import re
from collections import deque
from pathlib import Path
import time

from langchain_core.messages import HumanMessage
from minio import Minio
from minio.deleteobjects import DeleteObject

from processor.import_processor.base import BaseNode, setup_logging
from processor.import_processor.exceptions import StateFieldError, FileProcessingError
from processor.import_processor.state import ImportGraphState
from utils.llm_client import get_llm_client
from utils.minio_client import get_minio_client


class NodeMDImg(BaseNode):

    name = "node_md_img"

    def process(self, state: ImportGraphState):
        # print(self.name)
        md_content, md_path_obj, images_dir = self._step1_get_content(state)

        if not images_dir.exists():
            self.logger.info("无图片文件夹，跳过图片处理")
            return {
                "md_content": md_content,
                "md_path_obj": md_path_obj,
                "images_dir": images_dir
            }

        # 扫描并筛选md中引用的图片
        target_images = self._step2_scan_images(md_content, images_dir)

        # 调用多模态大模型生成图片摘要
        summaries = self._step3_generate_summaries(md_path_obj.stem, target_images)

        # 上传图片并替换md_content中的summary和url
        new_md_content = self._step4_upload_and_replace(md_path_obj.stem, target_images, summaries, md_content)

        # 备份并保存新MD文件
        new_md_file_path = self._step5_backup_new_md_file(md_path_obj, new_md_content)

        return {
            "md_content": new_md_content,
            "md_path": str(new_md_file_path)
        }

    def _step1_get_content(self, state: ImportGraphState):
        md_path = state.get("md_path")

        if not md_path:
            raise StateFieldError(field_name="md_path", expected_type=str)

        md_path_obj = Path(md_path)

        if not md_path_obj.exists():
            raise FileProcessingError(message=f"MD文件{md_path_obj.name}不存在")

        md_content = state["md_content"]

        if md_content is not None:
            self.logger.info(f"md_content不为空, 预览: {md_content[:100]}")

        images_dir = md_path_obj.parent / "images"

        return md_content, md_path_obj, images_dir


    def _step2_scan_images(self, md_content: str, images_dir: Path):
        target_images = []

        for image_file in os.listdir(images_dir):
            file_ext = os.path.splitext(image_file)[1].lower()
            if file_ext not in self.config.image_extensions:
                self.logger.warning(f"图片格式不支持，跳过: {image_file}")
                continue

            img_path = str(images_dir / image_file)

            context = self._find_image_in_md(md_content, image_file)

            if not context:
                self.logger.warning(f"图片未在MD中引用，跳过处理: {image_file}")
                continue

            target_images.append((image_file, img_path, context))

        return target_images

    @staticmethod
    def _find_image_in_md(md_content: str, image_file: str, context_len: int=100):
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")

        match = pattern.search(md_content)
        if not match:
            return None

        start, end = match.span()
        pre_text = md_content[max(0, start - context_len): start]
        post_text = md_content[end:min(len(md_content), end + context_len)]

        # print("图片下文：",post_text)

        return pre_text, post_text

    def _step3_generate_summaries(self, doc_stem: str, target_images: list[tuple[str, str, tuple[str, str]]]):
        summaries = {}

        request_times = deque()

        for image_file, image_path, context in target_images:

            self._apply_api_rate_limit(request_times, max_requests = 1500)

            summaries[image_file] = self._summarize_image(image_path, root_file_name = doc_stem, image_content = context)

        return summaries



    def _apply_api_rate_limit(self, request_times: deque[float], max_requests: int, window_seconds: int = 60):
        current_time = time.time()

        while request_times and current_time - request_times[0] >= window_seconds:
            request_times.popleft()

        if len(request_times) >= max_requests:
            sleep_duration = window_seconds - (current_time - request_times[0])
            if sleep_duration > 0:
                self.logger.info(f"触发API速率限制, 窗口{window_seconds}秒内最多发送{max_requests}次请求, 自动等待{sleep_duration:.2f}秒")
                time.sleep(sleep_duration)
                current_time = time.time()
                while request_times and current_time - request_times[0] >= window_seconds:
                    request_times.popleft()

        request_times.append(current_time)
        self.logger.info(f"API请求时间戳已记录, 当前{window_seconds}秒窗口内请求数: {len(request_times)}")


    def _summarize_image(self, image_path: str, root_file_name: str, image_content: tuple[str, str]):
        with open(image_path, "rb") as image_file:
            base64_image = base64.b64encode(image_file.read()).decode("utf-8")

        try:
            vision_model = get_llm_client(model = "qwen3-vl-flash")
            messages = [
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": f"这是{root_file_name}文件中的一张图片, 图片上文部分为{image_content[0]}, 下文部分为{image_content[1]}, 用中文简要总结这张图片的内容, 用于markdown图片标题"
                        },
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{base64_image}"
                            }
                        }
                    ]
                )
            ]

            response = vision_model.invoke(messages)

            img_desc = response.content.strip().replace("\n", "")

            return img_desc

        except Exception as e:
            self.logger.error(f"图像总结失败: {image_path}, 错误{e}")
            return "图片描述"

    def _step4_upload_and_replace(self, doc_stem: str, target_images: list[tuple[str, str, tuple[str, str]]],
                                  summaries: dict[str, str], md_content: str):

        minio_client = get_minio_client()

        upload_dir = f"{self.config.minio_img_dir}/{doc_stem}".replace(" ", "")

        # 清理该文档对应的minio旧目录
        self._clean_minio_directory(minio_client, upload_dir)

        # 返回每张图片的minio映射地址
        urls = self._url_map(minio_client, upload_dir, target_images)

        # 合并图片摘要和url，过滤上传失败的图片
        image_info = self._merge_summary_and_url(summaries, urls)

        # 替换md内容中的本地图片引用为minio地址并填充摘要
        new_md_content = self._process_md_file(md_content, image_info)

        return new_md_content

    def _clean_minio_directory(self, minio_client: Minio, upload_dir: str):
        try:
            objects_to_delete = minio_client.list_objects(self.config.minio_bucket, prefix = upload_dir, recursive = True)

            delete_list = [DeleteObject(obj.object_name) for obj in objects_to_delete]
            if delete_list:
                errors = minio_client.remove_objects(self.config.minio_bucket, delete_list)
                for error in errors:
                    self.logger.error(f"删除失败: {error}")
        except Exception as e:
            self.logger.error(f"清理minio没目录失败: {e}")

    def _url_map(self, minio_client: Minio, upload_dir: str, target_images: list[tuple[str, str, tuple[str, str]]]):
        urls = {}
        for img_file, img_path, _ in target_images:
            object_name = f"{upload_dir}/{img_file}"
            urls[img_file] = self._upload_to_minio(minio_client, img_path, object_name)

        return urls

    def _upload_to_minio(self, minio_client: Minio, local_path: str, object_name: str):
        try:
            minio_client.fput_object(
                bucket_name = self.config.minio_bucket,
                object_name = object_name,
                file_path = local_path,
                content_type = f"image/{os.path.splitext(local_path)[1][1:]}"
            )

            base_url = f"http://{self.config.minio_endpoint}/{self.config.minio_bucket}"

            object_url = f"{base_url}/{object_name}"

            self.logger.info(f"上传成功, 图片地址为{object_url}")

            return object_url

        except Exception as e:
            self.logger.error(f"图片上传MinIO失败：{local_path}, 错误信息: {str(e)}")

    def _merge_summary_and_url(self, summaries: dict[str, str], urls: dict[str, str]):
        image_info = {}

        for image_file, summary in summaries.items():
            if url := urls.get(image_file):
                image_info[image_file] = (summary, url)
        return image_info

    def _process_md_file(self, md_content: str, image_info: dict[str, str]):
        for image_file, (summary, url) in image_info.items():
            pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")

            md_content = pattern.sub(lambda m:f"![{summary}]({url})", md_content)

        self.logger.info(f"MD文件图片引用替换完成, 共替换{len(image_info)}处图片引用")

        return md_content

    def _step5_backup_new_md_file(self, md_path_obj: Path, new_md_content: str):
        new_md_file_path = md_path_obj.with_stem(md_path_obj.stem + "_new")

        with open(new_md_file_path, "w", encoding="utf-8") as f:
            f.write(new_md_content)

        self.logger.info(f"处理后MD文件已保存, 新文件路径: {new_md_file_path}")

        return new_md_file_path


if __name__ == "__main__":
    setup_logging()

    with open(r"D:\260525\phase4_git\knowledge_base\local_output\B530\auto\B530.md", "r", encoding="utf-8") as f:
        md_content = f.read()

    node = NodeMDImg()

    initial_state = {"md_path": r"D:\260525\phase4_git\knowledge_base\local_output\B530\auto\B530.md", "md_content": md_content}

    node.process(initial_state)










