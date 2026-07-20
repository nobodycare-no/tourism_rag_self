from datetime import datetime

from bson import ObjectId

from processor.query_processor.logger import logger

from pymongo import MongoClient, DESCENDING

from config.app_config import get_config


class HistoryMongoTool:
    def __init__(self):
        cfg = get_config()

        try:
            self.mongo_url = cfg.mongo_url

            self.db_name = cfg.mongo_db_name

            self.client = MongoClient(self.mongo_url)

            self.db = self.client[self.db_name]

            self.chat_message = self.db["chat_message"]

            self.chat_message.create_index([("session_id", 1), ("ts", -1)])

            logger.info(f"successfully connected to MongoDB: {self.db_name}")

        except Exception as e:
            logger.error(f"failed to connect to MongoDB: {e}")
            raise

_history_mongo_tool = None

def get_history_mongo_tool():
    global _history_mongo_tool

    if _history_mongo_tool is None:
        _history_mongo_tool = HistoryMongoTool()
    return _history_mongo_tool

def clear_history(session_id: str):
    mongo_tool = get_history_mongo_tool()

    try:
        result = mongo_tool.chat_message.delete_many({"session_id": session_id})

        logger.info(f"deleted {result.deleted_count} messages for session {session_id}")

        return result.deleted_count
    except Exception as e:
        logger.info(f"Error clearing history for session {session_id}: {e}")

        return 0

def save_chat_message(
        session_id: str,
        role: str,
        text: str,
        rewritten_query: str = "",
        item_names: list[str] = None,
        image_urls: list[str] = None,
        message_id: str = None
):
    ts = datetime.now().timestamp()

    document = {
        "session_id": session_id,
        "role": role,
        "text": text,
        "rewritten_query": rewritten_query,
        "item_names": item_names,
        "image_urls": image_urls,
        "ts": ts
    }

    mongo_tool = get_history_mongo_tool()

    if message_id:
        result = mongo_tool.chat_message.update_one(
            {"_id": ObjectId(message_id)},
            {"$set": document}
        )
        return message_id
    else:
        result = mongo_tool.chat_message.insert_one(document)

        return str(result.inserted_id)

def update_message_item_names(ids: list[str], item_names: list[str]):

    mongo_tool = get_history_mongo_tool()

    try:
        object_ids = [ObjectId(i) for i in ids]

        result = mongo_tool.chat_message.update_many(
            {"_id": {"$in": object_ids}},
            {"$set": {"item_names": item_names}}
        )

        logger.info(f"Updated {result.modified_count} records to item_names: {item_names}")

        return result.modified_count
    except Exception as e:
        logger.info(f"Error updating history item_names: {e}")
        return 0

def get_recent_messages(session_id: str, limit: int = 10):
    mongo_tool = get_history_mongo_tool()

    try:
        query = {"session_id": session_id}

        # 按照降序取最新的10条会话记录
        cursor = mongo_tool.chat_message.find(query).sort("ts", DESCENDING).limit(limit)

        # 实际喂给大模型的上下文需要按照真长对话顺序，反转列表
        messages = list(cursor)[::-1]

        return messages

    except Exception as e:
        logger.error(f"error getting recent messages: {e}")
        return []

if __name__ == "__main__":
    sid = "test_session"

    # save_chat_message(sid, "user", "你好，有烫金机吗？")

    # save_chat_message(sid, "assistant", "你好！请问你想询问哪个型号？")

    # save_chat_message(sid, "user", "brother的HAK180烫金机")

    save_chat_message(sid, "assistant", "有的")