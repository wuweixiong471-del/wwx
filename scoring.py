"""IELTS scoring engine — raw-score-to-band conversion and rubric definitions."""

# ── Raw Score → Band (Academic) ──────────────────────────────

LISTENING_BAND = {
    40: 9.0, 39: 9.0, 38: 8.5, 37: 8.5, 36: 8.0, 35: 8.0,
    34: 7.5, 33: 7.5, 32: 7.5, 31: 7.0, 30: 7.0,
    29: 6.5, 28: 6.5, 27: 6.5, 26: 6.5, 25: 6.0, 24: 6.0, 23: 6.0,
    22: 5.5, 21: 5.5, 20: 5.5, 19: 5.5, 18: 5.5,
    17: 5.0, 16: 5.0, 15: 4.5, 14: 4.5, 13: 4.5,
    12: 4.0, 11: 4.0, 10: 4.0, 9: 3.5, 8: 3.5, 7: 3.5, 6: 3.5,
    5: 3.0, 4: 3.0, 3: 2.5, 2: 2.0, 1: 1.0, 0: 0.0,
}

READING_ACADEMIC_BAND = {
    40: 9.0, 39: 9.0, 38: 8.5, 37: 8.5, 36: 8.0, 35: 8.0,
    34: 7.5, 33: 7.5, 32: 7.0, 31: 7.0, 30: 7.0,
    29: 6.5, 28: 6.5, 27: 6.5, 26: 6.0, 25: 6.0, 24: 6.0, 23: 6.0,
    22: 5.5, 21: 5.5, 20: 5.5, 19: 5.5,
    18: 5.0, 17: 5.0, 16: 5.0, 15: 5.0,
    14: 4.5, 13: 4.5, 12: 4.0, 11: 4.0, 10: 4.0, 9: 3.5, 8: 3.5,
    7: 3.0, 6: 3.0, 5: 2.5, 4: 2.5, 3: 2.0, 2: 1.5, 1: 1.0, 0: 0.0,
}


def score_listening(correct: int, total: int = 40) -> dict:
    """Convert listening raw score to band."""
    band = LISTENING_BAND.get(correct, 0.0)
    accuracy = round(correct / total * 100, 1) if total > 0 else 0
    return {"correct": correct, "total": total, "band": band, "accuracy": accuracy}


def score_reading(correct: int, total: int = 40) -> dict:
    """Convert reading raw score to band (Academic)."""
    band = READING_ACADEMIC_BAND.get(correct, 0.0)
    accuracy = round(correct / total * 100, 1) if total > 0 else 0
    return {"correct": correct, "total": total, "band": band, "accuracy": accuracy}


# ── Writing Rubric ────────────────────────────────────────────

WRITING_BAND_DESCRIPTORS = {
    "TR": {
        9: "完全满足题目所有要求，论点充分展开，立场清晰有力",
        8: "充分回应题目，论点展开良好，偶尔有小疏漏",
        7: "回应了题目的所有部分，立场清晰，论点充分但偶有概括过度",
        6: "回应了题目主要部分，但部分论点不够充分，结论可能不清晰",
        5: "只部分回应题目，论点有限，可能跑题或遗漏某些部分",
        4: "对题目的回应有限，论点很少，可能严重跑题",
    },
    "CC": {
        9: "逻辑流畅自然，衔接手段运用自如，段落组织精妙",
        8: "逻辑清晰，衔接自然，段落组织合理",
        7: "逻辑清晰，衔接自然，段落组织合理，偶尔过度使用连接词",
        6: "有逻辑但衔接有时机械，段落内可能缺少连贯性",
        5: "逻辑不够清晰，段落组织混乱，连接词使用不当",
        4: "逻辑不清，缺乏段落组织，连接词使用错误",
    },
    "LR": {
        9: "词汇量丰富，运用精准自然，搭配地道",
        8: "词汇量足够，能灵活使用不常见词汇，偶尔有小错",
        7: "词汇量足够，能灵活使用不常见词汇，偶尔有搭配错误",
        6: "词汇基本够用，尝试使用不常见词汇但有时不准确",
        5: "词汇有限，经常重复，搭配错误较多",
        4: "词汇非常有限，频繁重复基础词汇，搭配错误严重",
    },
    "GRA": {
        9: "语法结构丰富多样，完全准确，运用自如",
        8: "使用多种复杂句型，错误极少且不影响理解",
        7: "使用多种复杂句型，错误少且不影响理解",
        6: "混合使用简单句和复杂句，有语法错误但不频繁",
        5: "句型有限，错误频繁，部分影响理解",
        4: "句型非常有限，错误很多且严重影响理解",
    },
}


def overall_band(listening: float, reading: float, writing: float, speaking: float) -> float:
    """Calculate overall IELTS band (0.25/0.75 round up)."""
    scores = [s for s in [listening, reading, writing, speaking] if s > 0]
    if not scores:
        return 0.0
    avg = sum(scores) / len(scores)
    whole = int(avg)
    frac = avg - whole
    if frac < 0.25:
        return float(whole)
    elif frac < 0.75:
        return whole + 0.5
    else:
        return float(whole + 1)
