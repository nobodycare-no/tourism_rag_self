from threading import Lock

from pymilvus import MilvusClient

from config.app_config import get_config

_milvus_client = None
_milvus_client_lock = Lock()


def get_milvus_client():
    global _milvus_client

    if _milvus_client is not None:
        return _milvus_client

    # Multiple import tasks can initialize Milvus at the same time. Keep the
    # client private until its database has been created and selected.
    with _milvus_client_lock:
        if _milvus_client is not None:
            return _milvus_client

        cfg = get_config()
        client = MilvusClient(uri=cfg.milvus_url, token="")

        db_name = cfg.milvus_db_name
        if db_name not in client.list_databases():
            client.create_database(db_name)
            print(f"已创建数据库: {db_name}")

        client.use_database(db_name)
        _milvus_client = client

        return client


if __name__ == '__main__':
    milvus_client = get_milvus_client()
    print(milvus_client.list_databases())
