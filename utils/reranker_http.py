import dashscope

from config.app_config import get_config


def rerank_documents(query: str, documents: list[str]):

    cfg = get_config()
    dashscope.api_key = cfg.openai_api_key

    response = dashscope.TextReRank.call(
        model = cfg.rerank_model,
        query = query,
        documents = documents,
        top_n = len(documents),
        return_documents = False,
        instruct = cfg.rerank_instruct
    )

    status_code = response.get("status_code")
    if status_code != 200:
        message = response.get("message")
        raise RuntimeError(f"DashScope rerank调用失败: {message}")

    results = response.output.get("results", [])

    # 占位数组，保证即使缺失了一些文档的处理（返回零分）也能返回正确结果
    scores = [0.0] * len(documents)

    for item in results:

        # 这里的index对应原doc的初始index，为保证最终scores的顺序与documents的顺序一一对应
        index = item.get("index")
        score = item.get("relevance_score")
        scores[int(index)] = float(score)
    return scores