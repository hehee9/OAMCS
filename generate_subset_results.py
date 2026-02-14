"""
OAMCS 서브 데이터셋 결과 생성기

results.json (Full 100문항)에서 서브 데이터셋(default/hard/expert)에
해당하는 문항만 필터링하여 별도 결과 파일을 생성합니다.

사용법:
    python generate_subset_results.py                          # 전체 서브셋 생성
    python generate_subset_results.py --subset default         # 특정 서브셋만
    python generate_subset_results.py --input results.json     # 입력 파일 지정
    python generate_subset_results.py --output-dir .           # 출력 디렉토리 지정
"""

import argparse
import json
import time
from pathlib import Path


BASE_DIR = Path(__file__).parent
QUESTIONS_DIR = BASE_DIR / "문제 목록"

SUBSETS = {
    "default": QUESTIONS_DIR / "OAMCS-default.json",
    "hard": QUESTIONS_DIR / "OAMCS-hard.json",
    "expert": QUESTIONS_DIR / "OAMCS-expert.json",
}


def load_prices(config_path: Path) -> dict[str, dict]:
    """config.json에서 모델별 price 정보 로드"""
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return {
        m["name"]: m["price"]
        for m in config.get("models", [])
        if "price" in m
    }


def generate_subset_result(results_data: dict, question_ids: set,
                           subset_name: str, prices: dict) -> dict:
    """Full 결과에서 서브셋 결과를 생성"""
    # 1. 해당 문항만 필터
    filtered = [
        r for r in results_data["results"]
        if r["question_number"] in question_ids
    ]

    # 2. 모델-프롬프트별 summary 재계산
    summary = {}
    for r in filtered:
        model_name = r["model_name"]
        r_prompt = r.get("prompt_file")

        if r_prompt:
            prompt_stem = Path(r_prompt).stem
            summary_key = f"{model_name} [{prompt_stem}]"
        else:
            summary_key = model_name

        if summary_key not in summary:
            summary[summary_key] = {
                "model_name": model_name,
                "prompt_file": r_prompt,
                "total": 0,
                "correct": 0,
                "failed": 0,
                "no_answer": 0,
                "total_input_tokens": 0,
                "total_output_tokens": 0,
                "estimated_cost_usd": 0.0,
            }

        s = summary[summary_key]
        s["total"] += 1

        if r.get("is_correct") is True:
            s["correct"] += 1
        elif not r.get("success"):
            s["failed"] += 1
        elif r.get("extracted_answer") is None:
            s["no_answer"] += 1

        s["total_input_tokens"] += r.get("input_tokens") or 0
        s["total_output_tokens"] += r.get("output_tokens") or 0

    # 3. 정답률 및 비용 계산
    for summary_key, s in summary.items():
        s["accuracy"] = (
            round(s["correct"] / s["total"] * 100, 1)
            if s["total"] > 0 else 0.0
        )

        price = prices.get(s["model_name"])
        if price:
            cost = (
                s["total_input_tokens"] * price.get("input", 0)
                + s["total_output_tokens"] * price.get("output", 0)
            ) / 1_000_000
            s["estimated_cost_usd"] = round(cost, 4)

    # 4. 메타데이터
    metadata = {
        "benchmark": subset_name,
        "source": "results.json",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_questions": len(question_ids),
        "models_used": list(summary.keys()),
        "prompts_used": list(set(
            r.get("prompt_file") for r in filtered if r.get("prompt_file")
        )),
    }

    return {
        "metadata": metadata,
        "summary": summary,
        "results": filtered,
    }


def main():
    parser = argparse.ArgumentParser(
        description="OAMCS Full 결과에서 서브 데이터셋별 결과 파일 생성"
    )
    parser.add_argument(
        "--input", default=str(BASE_DIR / "results.json"),
        help="입력 결과 파일 (기본: results.json)"
    )
    parser.add_argument(
        "--output-dir", default=str(BASE_DIR),
        help="출력 디렉토리 (기본: 현재 디렉토리)"
    )
    parser.add_argument(
        "--subset", choices=list(SUBSETS.keys()),
        help="특정 서브셋만 생성 (미지정시 전체)"
    )
    parser.add_argument(
        "--config", default=str(BASE_DIR / "config.json"),
        help="설정 파일 경로 (비용 계산용)"
    )
    args = parser.parse_args()

    # 입력 로드
    input_path = Path(args.input)
    if not input_path.exists():
        print(f"오류: 입력 파일을 찾을 수 없습니다: {input_path}")
        return

    with open(input_path, "r", encoding="utf-8") as f:
        results_data = json.load(f)

    total_results = len(results_data["results"])
    print(f"입력: {input_path} ({total_results}건)")

    prices = load_prices(Path(args.config))
    output_dir = Path(args.output_dir)

    # 처리할 서브셋 결정
    targets = {args.subset: SUBSETS[args.subset]} if args.subset else SUBSETS

    for subset_key, subset_path in targets.items():
        if not subset_path.exists():
            print(f"경고: 서브셋 파일 없음, 건너뜀: {subset_path}")
            continue

        # 서브셋 문항 ID 추출
        with open(subset_path, "r", encoding="utf-8") as f:
            subset_data = json.load(f)
        question_ids = {q["id"] for q in subset_data["questions"]}

        subset_name = f"OAMCS-{subset_key}"
        result = generate_subset_result(
            results_data, question_ids, subset_name, prices
        )

        # 저장
        output_path = output_dir / f"results-{subset_key}.json"
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)

        # 요약 출력
        n_results = len(result["results"])
        n_models = len(result["summary"])
        print(f"\n=== {subset_name} ({len(question_ids)}문항) ===")
        print(f"결과: {n_results}건, 모델: {n_models}개 → {output_path.name}")

        for key, s in result["summary"].items():
            print(f"  {key}: {s['correct']}/{s['total']} ({s['accuracy']}%)")


if __name__ == "__main__":
    main()
