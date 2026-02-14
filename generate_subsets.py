"""
OAMCS 데이터셋 변형 생성기

results.json의 모델별 정답률 데이터를 기반으로
카테고리별 난이도 순위에 따라 데이터셋 서브셋을 생성합니다.

사용법:
    python generate_subsets.py
"""

import json
from pathlib import Path
from collections import defaultdict


BASE_DIR = Path(__file__).parent
RESULTS_FILE = BASE_DIR / "results.json"
FULL_FILE = BASE_DIR / "문제 목록" / "OAMCS-Full.json"
OUTPUT_DIR = BASE_DIR / "문제 목록"

# 데이터셋 정의: (이름, 카테고리별 순위 목록) - 순위는 1-indexed, 정답률 오름차순
SUBSETS = {
    "OAMCS-expert": [1, 2, 3],
    "OAMCS-hard": [1, 3, 5],
    "OAMCS-default": [2, 5, 7],
}


def calc_question_accuracy(results_data: dict) -> dict[int, float]:
    """문항별 정답률 계산 (success=true인 결과만 대상)"""
    q_stats = defaultdict(lambda: {"correct": 0, "total": 0})

    for r in results_data["results"]:
        if not r.get("success"):
            continue
        qnum = r["question_number"]
        q_stats[qnum]["total"] += 1
        if r.get("is_correct"):
            q_stats[qnum]["correct"] += 1

    return {
        qnum: s["correct"] / s["total"] * 100 if s["total"] > 0 else 0
        for qnum, s in q_stats.items()
    }


def get_category_for_question(qnum: int, categories: list) -> str:
    """문항 번호로 카테고리 레이블 반환"""
    for cat in categories:
        lo, hi = cat["range"]
        if lo <= qnum <= hi:
            return cat["label"]
    return ""


def rank_by_category(accuracy: dict, categories: list) -> dict[str, list[int]]:
    """카테고리별로 문항을 정답률 오름차순(어려운 순)으로 정렬하여 반환"""
    cat_questions = defaultdict(list)

    for qnum, acc in accuracy.items():
        label = get_category_for_question(qnum, categories)
        if label:
            cat_questions[label].append((qnum, acc))

    ranked = {}
    for label, items in cat_questions.items():
        items.sort(key=lambda x: (x[1], x[0]))  # 정답률 오름차순, 동률시 번호순
        ranked[label] = [qnum for qnum, _ in items]

    return ranked


def generate_subset(name: str, ranks: list[int], ranked: dict,
                    full_data: dict) -> dict:
    """서브셋 JSON 데이터 생성"""
    selected_ids = set()
    for label, ordered in ranked.items():
        for rank in ranks:
            idx = rank - 1  # 0-indexed
            if idx < len(ordered):
                selected_ids.add(ordered[idx])

    questions = [q for q in full_data["questions"] if q["id"] in selected_ids]
    questions.sort(key=lambda q: q["id"])

    return {
        "name": name,
        "description": full_data["description"],
        "version": full_data["version"],
        "template": full_data["template"],
        "total_questions": len(questions),
        "categories": full_data["categories"],
        "questions": questions,
    }


def main():
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        results_data = json.load(f)
    with open(FULL_FILE, "r", encoding="utf-8") as f:
        full_data = json.load(f)

    accuracy = calc_question_accuracy(results_data)
    ranked = rank_by_category(accuracy, full_data["categories"])

    # 순위 테이블 출력
    print("=== 카테고리별 난이도 순위 (정답률 오름차순) ===\n")
    for cat in full_data["categories"]:
        label = cat["label"]
        ordered = ranked.get(label, [])
        print(f"[{label}]")
        for i, qnum in enumerate(ordered):
            acc = accuracy.get(qnum, 0)
            print(f"  {i+1}위: Q{qnum:>3} ({acc:.1f}%)")
        print()

    # 서브셋 생성
    for name, ranks in SUBSETS.items():
        subset = generate_subset(name, ranks, ranked, full_data)
        output_path = OUTPUT_DIR / f"{name}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(subset, f, ensure_ascii=False, indent=2)

        ids = [q["id"] for q in subset["questions"]]
        print(f"{name}: {len(ids)}문항 → {output_path.name}")
        print(f"  문항: {ids}\n")


if __name__ == "__main__":
    main()
