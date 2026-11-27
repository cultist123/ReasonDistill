"""数学题的 prompt 格式、思考块拆分、答案抽取和判分。"""

import re

INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


def format_question(question):
    return f"{question.strip()}\n\n{INSTRUCTION}"


def build_prompts(tokenizer, questions):
    """用 Qwen3 的 chat template 拼 prompt，开启思考模式。"""
    return [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": format_question(q)}],
            tokenize=False, add_generation_prompt=True, enable_thinking=True,
        )
        for q in questions
    ]


def split_thinking(text):
    """'<think>\\nAAA\\n</think>\\n\\nBBB' -> ('AAA', 'BBB')。
    有 <think> 没 </think> 说明思考被截断，回答为空；完全没有思考标签（如 API 返回的内容）则整段是回答。"""
    if "<think>" not in text and "</think>" not in text:
        return "", text.strip()
    if "</think>" not in text:
        return text.replace("<think>", "").strip(), ""
    reasoning, answer = text.split("</think>", 1)
    return reasoning.replace("<think>", "").strip(), answer.strip()


def build_completion(reasoning, answer):
    """学生要学的 assistant 文本。"""
    return f"<think>\n{reasoning}\n</think>\n\n{answer}"


def last_boxed(text):
    """取最后一个 \\boxed{...} 的内容，处理嵌套花括号。"""
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    i = start + len("\\boxed{")
    depth = 1
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i:j]
    return None


def normalize(ans):
    ans = ans.replace(" ", "").replace("\\left", "").replace("\\right", "")
    ans = ans.replace("dfrac", "frac").replace("$", "").rstrip(".")
    return ans


def score(text, gold):
    """返回 (是否正确, 抽出的答案)。只看 </think> 之后的最终回答。"""
    _, answer = split_thinking(text)
    pred = last_boxed(answer)
    if pred is None:
        return False, None
    return normalize(pred) == normalize(gold), pred
