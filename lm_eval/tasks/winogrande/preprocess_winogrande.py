def doc_to_text(doc):
    answer_to_num = {"1": 0, "2": 1}
    return answer_to_num[doc["answer"]]


def doc_to_target(doc):
    idx = doc["sentence"].index("_") + 1
    return doc["sentence"][idx:].strip()


def doc_to_choice(doc):
    idx = doc["sentence"].index("_")
    options = [doc["option1"], doc["option2"]]
    return [doc["sentence"][:idx] + opt for opt in options]


def bpb_text(doc):
    """Return the sentence prefix before the fill-in-the-blank answer."""
    return doc["sentence"][: doc["sentence"].index("_")]


def bpb_target(doc):
    """Return the correct option followed by the exact sentence suffix."""
    blank_index = doc["sentence"].index("_")
    option = doc[f"option{doc['answer']}"]
    return option + doc["sentence"][blank_index + 1 :]
