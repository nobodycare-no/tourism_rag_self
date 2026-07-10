from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import FileProcessingError, StateFieldError, ValidationError
from processor.import_processor.state import ImportGraphState

from pathlib import Path


class NodeEntry(BaseNode):

    name = "node_entry"

    def process(self, state: ImportGraphState):
        # print(self.name)

        import_file_path = state.get("import_file_path")

        if not import_file_path:
            raise StateFieldError(field_name="import_file_path", expected_type=str)

        file_path_obj = Path(import_file_path)
        if not file_path_obj.exists():
            raise FileProcessingError(message=f"文件{file_path_obj.name}不存在")

        file_suffix = Path(import_file_path).suffix

        if file_suffix == ".pdf":
            return {"is_pdf_read_enabled": True, "pdf_path": import_file_path, "file_title": file_path_obj.stem}
        elif file_suffix == ".md":
            return {"is_md_read_enabled": True, "md_path": import_file_path, "file_title": file_path_obj.stem}
        else:
            raise ValidationError(message=f"该文件的后缀格式{file_suffix}不支持")