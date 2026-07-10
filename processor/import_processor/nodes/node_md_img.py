import os
import re
from pathlib import Path

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, FileProcessingError
from processor.import_processor.state import ImportGraphState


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

    def _step1_get_content(self, state: ImportGraphState):
        md_path = state.get("md_path")

        if not md_path:
            raise StateFieldError(field_name="md_path", expected_type=str)

        md_path_obj = Path(md_path)

        if not md_path_obj.exists():
            raise FileProcessingError(message=f"MD文件{md_path_obj.name}不存在")

        md_content = state["md_content"]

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


    def _find_image_in_md(self, md_content: str, image_file: str, context_len: int=100):
        pattern = re.compile(r"!\[.*?\]\(.*?" + re.escape(image_file) + r".*?\)")

        match = pattern.search(md_content)
        if not match:
            return None

        start, end = match.span()
        pre_text = md_content[max(0, start - context_len): start]
        post_text = md_content[end:min(len(md_content), end + context_len)]

        return pre_text, post_text