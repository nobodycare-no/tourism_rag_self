import shutil
import zipfile
from pathlib import Path
import time

import requests
from dotenv import load_dotenv

from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError, FileProcessingError, PdfConversionError
from processor.import_processor.state import ImportGraphState

# load_dotenv()

class NodePDFToMD(BaseNode):

    name = "node_pdf_to_md"

    def process(self, state: ImportGraphState):
        # print(self.name)

        pdf_path_obj, input_path_obj, output_path_obj = self._step1_validate_paths(state)

        full_zip_url = self._step2_upload_and_poll(pdf_path_obj)

        md_path = self._step3_download_and_extract(full_zip_url, output_path_obj, pdf_path_obj.stem)

        with open(md_path, "r", encoding="utf-8") as f:
            md_content = f.read()

        return {"md_path": md_path, "md_content": md_content}


    def _step1_validate_paths(self, state: ImportGraphState):
        pdf_path = state.get("pdf_path")

        if not pdf_path:
            raise StateFieldError(field_name="pdf_path", expected_type=str)

        input_dir = state.get("input_dir")
        output_dir = state.get("output_dir")

        if not input_dir:
            raise StateFieldError(field_name="input_dir", expected_type=str)
        if not output_dir:
            raise StateFieldError(field_name="output_dir", expected_type=str)

        pdf_path_obj = Path(pdf_path)
        input_path_obj = Path(input_dir)
        output_dir_obj = Path(output_dir)

        if not pdf_path_obj.exists():
            raise FileProcessingError(message=f"PDF文件{pdf_path_obj.name}不存在")

        if not input_path_obj.exists():
            raise FileProcessingError(message=f"导入目录{input_path_obj.name}不存在")

        if not output_dir_obj.exists():
            self.logger.info(f"输出目录不存在，自动创建：{output_dir_obj.absolute()}")
            output_dir_obj.mkdir(parents=True, exist_ok=True)

        return pdf_path_obj, input_path_obj, output_dir_obj

    def _step2_upload_and_poll(self, pdf_path_obj: Path):

        # 批量文件上传
        token = self.config.mineru_api_token
        url = f"{self.config.mineru_api_base}/file-urls/batch"
        header = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}"
        }
        data = {
            "files": [
                {"name": pdf_path_obj.name}
            ],
            "model_version": "vlm"
        }
        file_path = [str(pdf_path_obj)]
        try:
            response = requests.post(url, headers=header, json=data)
            if response.status_code == 200:
                result = response.json()
                print('response success. result:{}'.format(result))
                if result["code"] == 0:
                    batch_id = result["data"]["batch_id"]
                    urls = result["data"]["file_urls"]
                    print('batch_id:{},urls:{}'.format(batch_id, urls))
                    for i in range(0, len(urls)):
                        with open(file_path[i], 'rb') as f:
                            res_upload = requests.put(urls[i], data=f)
                            if res_upload.status_code == 200:
                                print(f"{urls[i]} upload success")
                            else:
                                print(f"{urls[i]} upload failed")
                else:
                    print('apply upload url failed,reason:{}'.format(result["msg"]))
            else:
                print('response not success. status:{} ,result:{}'.format(response.status_code, response))
        except Exception as err:
            print(err)

        # 批量获取任务结果
        url = f"{self.config.mineru_api_base}/extract-results/batch/{batch_id}"
        start_time = time.time()
        timeout_seconds = 600
        poll_interval = 3
        self.logger.info(f"[任务轮询]最大超时:{timeout_seconds}s, batch_id:{batch_id}")

        while True:
            elapsed_time = time.time() - start_time
            if elapsed_time > timeout_seconds:
                raise TimeoutError(f"[任务轮询]超时！任务处理超{timeout_seconds}s, batch_id:{batch_id}")

            try:
                res = requests.get(url, headers=header, timeout = 10)
            except Exception as e:
                self.logger.warning(f"[任务轮询]网路请求异常，{poll_interval}秒后重试: {str(e)}, batch_id: {batch_id}")
                time.sleep(poll_interval)
                continue

            if res.status_code != 200:
                raise PdfConversionError(f"[任务轮询]HTTP请求失败，状态码: {res.status_code}, 响应内容: {res}")

            res_data = res.json()

            if res_data["code"] != 0:
                raise PdfConversionError(f"[任务轮询]业务错误，返回数据: {res_data}")

            extract_results = res_data["data"]["extract_result"]

            result_item = extract_results[0]
            data_state = result_item["state"]

            if data_state == "done":
                self.logger.info(f"[任务轮询]解析任务完成！总耗时{int(elapsed_time)}s，batch_id：{batch_id}")

                full_zip_url = result_item["full_zip_url"]
                self.logger.info(f"[任务轮询]返回ZIP包下载链接: {full_zip_url}, batch_id: {batch_id}")
                return full_zip_url

            elif data_state == "failed":
                err_msg = result_item.get("err_msg", "未知错误，无具体信息")

                raise PdfConversionError(f"[任务轮询]解析任务失败！, batch_id: {batch_id}, 错误信息: {err_msg}")

            else:
                self.logger.info(f"[任务轮询]处理中...已耗时{int(elapsed_time)}s, 状态: {data_state}, batch_id: {batch_id}")
                time.sleep(poll_interval)

    def _step3_download_and_extract(self, zip_url: str, output_dir_obj: Path, pdf_stem: str):
        self.logger.info(f"[ZIP下载]开始下载ZIP包: {zip_url}...")
        response = requests.get(zip_url)

        if response.status_code != 200:
            raise RuntimeError(f"[ZIP下载]ZIP包下载失败, 状态码: {response.status_code}, 响应结果: {response}")

        zip_save_path = output_dir_obj / f"{pdf_stem}_result.zip"
        with open(zip_save_path, "wb") as f:
            f.write(response.content)
        self.logger.info(f"[ZIP下载]ZIP包下载成功, 保存路径: {zip_save_path}")

        extract_target_dir = output_dir_obj / pdf_stem
        if extract_target_dir.exists():
            shutil.rmtree(extract_target_dir)
        self.logger.info(f"[ZIP解压]已清空旧的解压目录: {extract_target_dir}")

        # 创建解压目录
        extract_target_dir.mkdir(parents=True, exist_ok=True)

        # 解压
        self.logger.info(f"[ZIP解压]开始解压ZIP包: {output_dir_obj}...")
        with zipfile.ZipFile(zip_save_path, "r") as zip_file_obj:
            zip_file_obj.extractall(extract_target_dir)
        self.logger.info(f"[ZIP解压]ZIP解压完成，解压目录: {extract_target_dir}")

        # 重命名
        self.logger.info(f"[MD重命名]找到MinerU生成的full.md文件")
        target_md_file = extract_target_dir / "full.md"
        self.logger.info(f"[MD重命名]开始将full.md文件进行重命名")
        new_md_path = target_md_file.rename(extract_target_dir / f"{pdf_stem}.md")
        md_path = str(new_md_path.absolute())
        self.logger.info(f"[MD重命名]重命名成功，文件名：{new_md_path.name}")

        return md_path



if __name__ == "__main__":
    node = NodePDFToMD()
    initial_state = {"pdf_path": r"D:\260525\phase4_git\knowledge_base\local_input\manual_cs_250-1187-E_GC251DNS_V0100.pdf",
                     "input_dir": r"D:\260525\phase4_git\knowledge_base\local_input",
                     "output_dir": r"D:\260525\phase4_git\knowledge_base\local_output"}
    node.process(initial_state)