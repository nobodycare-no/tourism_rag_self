from pymilvus import MilvusClient

from config.app_config import get_config

_milvus_client = None

def get_milvus_client():
    global _milvus_client

    cfg = get_config()

    if _milvus_client is not None:
        return _milvus_client

    _milvus_client = MilvusClient(uri=cfg.milvus_url, token="")

    db_name = cfg.milvus_db_name
    if db_name not in _milvus_client.list_databases():
        _milvus_client.create_database(db_name)
        print(f"已创建数据库: {db_name}")

    _milvus_client.using_database(db_name)

    return _milvus_client

if __name__ == '__main__':
    milvus_client = get_milvus_client()
    print(milvus_client.list_databases())