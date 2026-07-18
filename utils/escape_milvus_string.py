def escape_milvus_string(item_name: str):
    safe_item_name = item_name.replace("\\", "\\\\").replace('"', '\\"').replace("'", "\\'")

    return safe_item_name
