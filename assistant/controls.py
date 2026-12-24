"""Conservative query controls applied before the legacy NLU."""
import re
from assistant.nlu import fold, words


def controls(text):
    raw = fold(text)
    result = dict(quantity=None, blocked_titles=[], versions=[], allow=False, add=False, remove=False,
                  remove_fields=[], error=None)
    count = re.search(r"\b(?:chi(?: lay| cho)?|lay|cho|goi y|them|tao(?: playlist)?)\s+(\d+)\s*(?:bai|ca khuc)\b", raw)
    if count:
        n = int(count[1])
        if not 1 <= n <= 100:
            result["error"] = "Số bài phải từ 1 đến 100."
        else:
            result["quantity"] = n
    for term in ("remix", "cover", "live", "acoustic"):
        if re.search(r"\b(?:khong(?: lay| nghe| phai)?|tranh|loai(?: bo)?|bo)\s+(?:ban |nhac )?" + term + r"\b", raw):
            result["versions"].append(term)
    if re.search(r"\bkhong (?:co |loi )?(?:loi|lyrics)\b|\bkhong co loi\b", raw):
        result["instrumental"] = True
    neg = re.search(r"(?:dung (?:goi y|phat)|khong (?:goi y|phat)) (?:bai(?: hat)? )?[\u0022“]?(.+?)[\u0022”]?$", raw)
    if neg and re.search(r"\bbai(?: hat)?\b", neg[0]):
        result["blocked_titles"].append(neg[1].strip(' "“”'))
    if re.search(r"\b(?:them (?!\d|bai\b|ca khuc\b|nua\b)\w+|ca ca|ca .+ cung)\b", raw):
        result["add"] = True
    if re.search(r"\b(?:cung duoc|cho phep|duoc tro lai)\b", raw):
        result["allow"] = True
    if re.search(r"\b(?:khong can .+ nua|bo dieu kien|go bo dieu kien|bo gioi han)\b", raw):
        result["remove"] = True
    if re.search(r"\b(?:bo|go bo|khong can) (?:gioi han|dieu kien) (?:ve )?nam\b", raw):
        result["remove_fields"] = ["year_min", "year_max", "exclude_year_ranges"]
    elif re.search(r"\b(?:bo|go bo|khong can) (?:gioi han|dieu kien) (?:ve )?ngon ngu\b", raw):
        result["remove_fields"] = ["language", "exclude_language"]
    elif re.search(r"\b(?:bo|go bo|khong can) (?:gioi han|dieu kien) (?:ve )?the loai\b", raw):
        result["remove_fields"] = ["genres", "exclude_genres"]
    return result


def version_matches(title, version):
    return bool(re.search(r"\b" + re.escape(version) + r"\b", fold(title)))
