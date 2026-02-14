"""
OAMCS Solver - 카카오톡봇 개발 능력 평가 자동 풀이 시스템

이 스크립트는 OAMCS(Overall Assessment of Messenger Bot Coding Skills) 문제를
ChatGPT/Gemini 등 LLM API에 자동으로 전송하고 답변을 수집·채점합니다.

주요 기능:
- 다중 모델 지원 (OpenAI, Google Gemini + OpenAI 호환 API)
- 스트리밍 응답 처리
- 병렬 실행 (ThreadPoolExecutor)
- 자동 채점 및 결과 요약
- 토큰 사용량 추적

사용법:
    python oamcs_solver.py --config config.json
    python oamcs_solver.py --config config.json --models "GPT-4o" "Gemini 2.5 Pro"
    python oamcs_solver.py --config config.json --questions 1 2 3
    python oamcs_solver.py --list-models
"""

import json
import time
import re
import argparse
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional
from dataclasses import dataclass, asdict, field
from concurrent.futures import ThreadPoolExecutor, as_completed
import requests

try:
    from openai import OpenAI
    import httpx
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from google import genai
    from google.genai import types
    GOOGLE_GENAI_AVAILABLE = True
except (ImportError, AttributeError):
    GOOGLE_GENAI_AVAILABLE = False


# ─── 데이터 클래스 ───────────────────────────────────────────────────────────

@dataclass
class OAMCSQuestion:
    """OAMCS 문제"""
    number: int
    text: str
    correct_answer: int
    category: str = ""


@dataclass
class ModelConfig:
    """LLM 모델 설정"""
    name: str
    api_type: str  # 'openai', 'google'
    api_key: str = ""
    model_id: str = ""
    max_tokens: int = 4096
    rate_limit_rpm: int = 10
    base_url: Optional[str] = None
    priority: int = 50
    reasoning_effort: Optional[str] = None    # OpenAI: "low", "medium", "high", "xhigh", "none"
    thinking_budget: Optional[int] = None     # Gemini: 128~32768
    thinking_level: Optional[str] = None      # Gemini 3.0: "HIGH", "MEDIUM", "LOW", "MINIMAL"
    supports_vision: bool = True
    price: Optional[Dict[str, float]] = None
    extra_body: Optional[Dict] = None
    comment: Optional[str] = None             # 문서화 목적


@dataclass
class APIResponse:
    """API 요청 응답"""
    question_number: int
    model_name: str
    raw_response: str
    extracted_answer: Optional[int]
    correct_answer: int
    is_correct: Optional[bool]
    timestamp: str
    success: bool
    error_message: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    prompt_file: Optional[str] = None


# ─── 문제 로더 ───────────────────────────────────────────────────────────────

def load_oamcs_questions(
    problems_file: str,
    question_numbers: Optional[List[int]] = None
) -> tuple[str, List[OAMCSQuestion]]:
    """OAMCS JSON 파일에서 문제 로드

    Returns:
        (template, questions): 프롬프트 템플릿과 문제 리스트
    """
    path = Path(problems_file)
    if not path.exists():
        raise FileNotFoundError(f"문제 파일을 찾을 수 없습니다: {path}")

    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    template = data.get("template", "{question}")

    questions = []
    for q in data.get("questions", []):
        question = OAMCSQuestion(
            number=q["id"],
            text=q["question"],
            correct_answer=q["answer"],
            category=q.get("category", "")
        )
        questions.append(question)

    if question_numbers:
        questions = [q for q in questions if q.number in question_numbers]

    return template, questions


# ─── 답변 추출 ───────────────────────────────────────────────────────────────

def extract_answer(response_text: str) -> Optional[int]:
    """LLM 응답에서 정답 번호 추출"""
    # 1차: "정답: 3", "정답 : 3", "정답:3" 등
    match = re.search(r'정답\s*:\s*(\d+)', response_text)
    if match:
        return int(match.group(1))

    # 2차: 마지막 줄의 단독 숫자
    lines = response_text.strip().split('\n')
    if lines:
        last = lines[-1].strip()
        if last.isdigit() and 1 <= int(last) <= 9:
            return int(last)

    return None


# ─── API 클라이언트 ──────────────────────────────────────────────────────────

class APIClient:
    """API 클라이언트 기본 클래스"""

    def __init__(self, config: ModelConfig):
        self.config = config
        self.last_request_time = 0
        self._rate_lock = threading.Lock()

    def rate_limit(self):
        """속도 제한 적용 (스레드 안전)"""
        with self._rate_lock:
            min_interval = 60.0 / self.config.rate_limit_rpm
            elapsed = time.time() - self.last_request_time
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            self.last_request_time = time.time()

    def send_request(self, prompt: str, question: OAMCSQuestion = None, system_prompt: str = None) -> APIResponse:
        raise NotImplementedError


class OpenAIClient(APIClient):
    """OpenAI API 클라이언트 (ChatGPT 및 OpenAI 호환 API)"""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI 패키지가 설치되지 않았습니다. 실행: pip install openai")

        timeout = httpx.Timeout(
            timeout=1800.0,
            read=1800.0,
            write=60.0,
            connect=10.0
        )

        kwargs = {
            "api_key": config.api_key,
            "timeout": timeout,
            "max_retries": 2
        }
        if config.base_url:
            kwargs["base_url"] = config.base_url

        self.client = OpenAI(**kwargs)

    def send_request(self, prompt: str, question: OAMCSQuestion = None, system_prompt: str = None) -> APIResponse:
        """OpenAI API에 요청 전송 (스트리밍)"""
        self.rate_limit()
        q_num = question.number if question else 0
        correct = question.correct_answer if question else 0

        try:
            # Codex 모델은 Responses API 사용
            if "codex" in self.config.model_id.lower():
                return self._send_responses_api(prompt, q_num, correct, system_prompt)

            # Chat Completions API
            messages = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})

            api_params = {
                "model": self.config.model_id,
                "messages": messages,
                "stream": True,
                "stream_options": {"include_usage": True},
                "max_completion_tokens": self.config.max_tokens
            }

            if self.config.reasoning_effort:
                api_params["reasoning_effort"] = self.config.reasoning_effort

            if self.config.extra_body:
                api_params["extra_body"] = self.config.extra_body

            response_texts = []
            usage_info = None
            stream = self.client.chat.completions.create(**api_params)
            for chunk in stream:
                if hasattr(chunk, 'usage') and chunk.usage:
                    usage_info = chunk.usage
                if chunk.choices and chunk.choices[0].delta.content:
                    response_texts.append(chunk.choices[0].delta.content)

            raw_response = "".join(response_texts)
            extracted = extract_answer(raw_response)

            input_tokens, output_tokens, total_tokens = self._extract_usage(usage_info)

            return APIResponse(
                question_number=q_num,
                model_name=self.config.name,
                raw_response=raw_response,
                extracted_answer=extracted,
                correct_answer=correct,
                is_correct=extracted == correct if extracted is not None else None,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                success=True,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens
            )

        except Exception as e:
            return APIResponse(
                question_number=q_num,
                model_name=self.config.name,
                raw_response="",
                extracted_answer=None,
                correct_answer=correct,
                is_correct=None,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                success=False,
                error_message=str(e)
            )

    def _send_responses_api(self, prompt: str, q_num: int, correct: int, system_prompt: str = None) -> APIResponse:
        """Responses API로 요청 (Codex 모델용)"""
        api_params = {
            "model": self.config.model_id,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}],
            "stream": True
        }

        if system_prompt:
            api_params["instructions"] = system_prompt

        if self.config.reasoning_effort:
            api_params["reasoning_effort"] = self.config.reasoning_effort

        response_texts = []
        usage_info = None
        stream = self.client.responses.create(**api_params)
        for chunk in stream:
            if hasattr(chunk, 'delta') and chunk.delta:
                response_texts.append(chunk.delta)
            if hasattr(chunk, 'usage') and chunk.usage:
                usage_info = chunk.usage

        raw_response = "".join(response_texts)
        extracted = extract_answer(raw_response)

        input_tokens, output_tokens, total_tokens = self._extract_usage(usage_info)

        return APIResponse(
            question_number=q_num,
            model_name=self.config.name,
            raw_response=raw_response,
            extracted_answer=extracted,
            correct_answer=correct,
            is_correct=extracted == correct if extracted is not None else None,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            success=True,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens
        )

    def _extract_usage(self, usage_info) -> tuple:
        """토큰 사용량 추출"""
        if not usage_info:
            return None, None, None

        input_tokens = getattr(usage_info, 'prompt_tokens', None) or getattr(usage_info, 'input_tokens', None)
        output_tokens = getattr(usage_info, 'completion_tokens', None) or getattr(usage_info, 'output_tokens', None)
        total_tokens = getattr(usage_info, 'total_tokens', None)

        if total_tokens is None and input_tokens and output_tokens:
            total_tokens = input_tokens + output_tokens

        return input_tokens, output_tokens, total_tokens


class GoogleClient(APIClient):
    """Google Gemini API 클라이언트"""

    def __init__(self, config: ModelConfig):
        super().__init__(config)
        if not GOOGLE_GENAI_AVAILABLE:
            raise ImportError("Google AI 패키지가 설치되지 않았습니다. 실행: pip install google-genai")

        self.client = genai.Client(api_key=config.api_key)
        self.model_id = config.model_id

    def send_request(self, prompt: str, question: OAMCSQuestion = None, system_prompt: str = None) -> APIResponse:
        """Google Gemini API에 요청 전송 (스트리밍)"""
        self.rate_limit()
        q_num = question.number if question else 0
        correct = question.correct_answer if question else 0

        try:
            # thinking_level이 설정된 경우 REST API 사용 (Gemini 3.0)
            if self.config.thinking_level:
                return self._send_rest_api_request(prompt, q_num, correct, system_prompt)

            content = [prompt]

            # Generation config 구성
            safety = [
                types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="BLOCK_NONE"),
                types.SafetySetting(category="HARM_CATEGORY_HARASSMENT", threshold="BLOCK_NONE"),
                types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH", threshold="BLOCK_NONE"),
                types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="BLOCK_NONE")
            ]

            config_kwargs = {"safety_settings": safety}
            if self.config.thinking_budget is not None:
                config_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_budget=self.config.thinking_budget
                )
            if system_prompt:
                config_kwargs["system_instruction"] = system_prompt
            gen_config = types.GenerateContentConfig(**config_kwargs)

            # 스트리밍 응답 처리
            response_texts = []
            usage_metadata = None
            stream = self.client.models.generate_content_stream(
                model=self.model_id,
                contents=content,
                config=gen_config
            )
            for chunk in stream:
                if hasattr(chunk, 'text') and chunk.text:
                    response_texts.append(chunk.text)
                if hasattr(chunk, 'usage_metadata') and chunk.usage_metadata:
                    usage_metadata = chunk.usage_metadata

            raw_response = "".join(response_texts)
            extracted = extract_answer(raw_response)

            input_tokens, output_tokens, total_tokens = self._extract_gemini_usage(usage_metadata)

            return APIResponse(
                question_number=q_num,
                model_name=self.config.name,
                raw_response=raw_response,
                extracted_answer=extracted,
                correct_answer=correct,
                is_correct=extracted == correct if extracted is not None else None,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                success=True,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=total_tokens
            )

        except Exception as e:
            return APIResponse(
                question_number=q_num,
                model_name=self.config.name,
                raw_response="",
                extracted_answer=None,
                correct_answer=correct,
                is_correct=None,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                success=False,
                error_message=str(e)
            )

    def _send_rest_api_request(self, prompt: str, q_num: int, correct: int, system_prompt: str = None) -> APIResponse:
        """Gemini 3 Pro/Flash용 직접 REST API 요청 (thinking_level 지원)"""
        url = (f"https://generativelanguage.googleapis.com/v1beta/models/"
               f"{self.model_id}:streamGenerateContent?alt=sse&key={self.config.api_key}")

        payload = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "thinkingConfig": {
                    "thinkingLevel": self.config.thinking_level,
                    "includeThoughts": True
                }
            },
            "safetySettings": [
                {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
                {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"}
            ]
        }

        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        response = requests.post(
            url,
            headers={"Content-Type": "application/json"},
            json=payload,
            stream=True,
            timeout=(30, 6000)
        )

        if response.status_code != 200:
            raise Exception(f"API Error {response.status_code}: {response.text}")

        response_texts = []
        usage_metadata = {}
        for line in response.iter_lines():
            if not line:
                continue
            line = line.decode('utf-8')

            if line.startswith('data: '):
                try:
                    chunk_data = json.loads(line[6:])
                    candidates = chunk_data.get('candidates', [])
                    if candidates:
                        for part in candidates[0].get('content', {}).get('parts', []):
                            if 'text' in part:
                                response_texts.append(part['text'])
                    if 'usageMetadata' in chunk_data:
                        usage_metadata = chunk_data['usageMetadata']
                except json.JSONDecodeError:
                    pass
            elif line.startswith('['):
                try:
                    for chunk_data in json.loads(line):
                        candidates = chunk_data.get('candidates', [])
                        if candidates:
                            for part in candidates[0].get('content', {}).get('parts', []):
                                if 'text' in part:
                                    response_texts.append(part['text'])
                        if 'usageMetadata' in chunk_data:
                            usage_metadata = chunk_data['usageMetadata']
                except json.JSONDecodeError:
                    pass

        raw_response = "".join(response_texts)
        extracted = extract_answer(raw_response)

        input_tokens = usage_metadata.get('promptTokenCount')
        output_tokens = usage_metadata.get('candidatesTokenCount')
        thoughts_tokens = usage_metadata.get('thoughtsTokenCount')
        total_tokens = usage_metadata.get('totalTokenCount')
        if thoughts_tokens and output_tokens:
            output_tokens = output_tokens + thoughts_tokens

        if not raw_response:
            return APIResponse(
                question_number=q_num, model_name=self.config.name,
                raw_response="", extracted_answer=None, correct_answer=correct,
                is_correct=None, timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                success=False, error_message="No content in streaming response (Safety block?)"
            )

        return APIResponse(
            question_number=q_num,
            model_name=self.config.name,
            raw_response=raw_response,
            extracted_answer=extracted,
            correct_answer=correct,
            is_correct=extracted == correct if extracted is not None else None,
            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
            success=True,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens
        )

    def _extract_gemini_usage(self, usage_metadata) -> tuple:
        """Gemini 토큰 사용량 추출"""
        if not usage_metadata:
            return None, None, None
        input_tokens = getattr(usage_metadata, 'prompt_token_count', None)
        output_tokens = getattr(usage_metadata, 'candidates_token_count', None)
        thoughts_tokens = getattr(usage_metadata, 'thoughts_token_count', None)
        total_tokens = getattr(usage_metadata, 'total_token_count', None)
        if thoughts_tokens and output_tokens:
            output_tokens = output_tokens + thoughts_tokens
        return input_tokens, output_tokens, total_tokens


# ─── 오케스트레이터 ──────────────────────────────────────────────────────────

class OAMCSSolver:
    """OAMCS 문제 풀이를 조율하는 메인 클래스"""

    def __init__(self, config_path: str):
        self.config_path = Path(config_path)
        self.config = self._load_config()
        self.model_priorities = {}
        self.clients = self._init_clients()

    def _load_config(self) -> dict:
        with open(self.config_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    def _init_clients(self) -> Dict[str, APIClient]:
        """설정된 모든 모델의 API 클라이언트 초기화"""
        clients = {}
        # 상위 api_keys에서 api_type별 기본 키 로드
        global_keys = self.config.get('api_keys', {})

        for model_data in self.config.get('models', []):
            # ModelConfig에 없는 필드 필터링
            valid_fields = {f.name for f in ModelConfig.__dataclass_fields__.values()}
            filtered_data = {k: v for k, v in model_data.items() if k in valid_fields}

            # api_key가 없으면 상위 api_keys에서 가져오기
            if 'api_key' not in filtered_data or not filtered_data.get('api_key'):
                api_type = filtered_data.get('api_type', '')
                if api_type in global_keys:
                    filtered_data['api_key'] = global_keys[api_type]
                else:
                    print(f"경고: 모델 '{filtered_data.get('name')}'의 API 키가 없습니다")
                    continue

            config = ModelConfig(**filtered_data)
            self.model_priorities[config.name] = config.priority

            if config.api_type == 'openai':
                clients[config.name] = OpenAIClient(config)
            elif config.api_type == 'google':
                clients[config.name] = GoogleClient(config)
            else:
                print(f"경고: 모델 '{config.name}'의 API 타입 '{config.api_type}'을(를) 알 수 없습니다")

        return clients

    def _send_with_catch(self, client: APIClient, model_name: str,
                         prompt: str, question: OAMCSQuestion,
                         system_prompt: str = None,
                         prompt_file: str = None) -> APIResponse:
        """개별 요청을 안전하게 실행"""
        try:
            response = client.send_request(prompt, question, system_prompt=system_prompt)
            response.prompt_file = prompt_file
            return response
        except Exception as e:
            return APIResponse(
                question_number=question.number,
                model_name=model_name,
                raw_response="",
                extracted_answer=None,
                correct_answer=question.correct_answer,
                is_correct=None,
                timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                success=False,
                error_message=f"Unhandled exception: {e}",
                prompt_file=prompt_file
            )

    def solve(self, models: Optional[List[str]] = None,
              question_numbers: Optional[List[int]] = None,
              system_prompt: str = None,
              prompt_file: str = None) -> List[APIResponse]:
        """문제 풀이 실행"""
        # 문제 로드
        problems_file = self.config.get('problems_file', '문제 목록/OAMCS-Full.json')
        problems_path = self.config_path.parent / problems_file
        template, questions = load_oamcs_questions(str(problems_path), question_numbers)

        if not questions:
            print("풀이할 문제가 없습니다.")
            return []

        if models is None:
            models = list(self.clients.keys())

        # 작업 목록 구성
        tasks = []
        for question in questions:
            prompt = template.replace("{question}", question.text)

            sorted_models = sorted(
                [m for m in models if m in self.clients],
                key=lambda m: self.model_priorities.get(m, 50),
                reverse=True
            )

            for model_name in sorted_models:
                client = self.clients[model_name]
                tasks.append((client, model_name, prompt, question, system_prompt, prompt_file))

        total = len(tasks)
        if total == 0:
            print("실행할 요청이 없습니다.")
            return []

        print(f"\n=== OAMCS Solver 시작 ===")
        print(f"문제 수: {len(questions)}")
        print(f"모델: {', '.join([m for m in models if m in self.clients])}")
        if system_prompt:
            print(f"시스템 프롬프트: 적용됨")
        print(f"총 요청 수: {total}\n")

        results: List[Optional[APIResponse]] = [None] * total
        max_workers = min(64, total)
        completed = 0

        try:
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_index = {}
                for idx, (client, model_name, prompt, question, sys_prompt, p_file) in enumerate(tasks):
                    future = executor.submit(
                        self._send_with_catch, client, model_name, prompt, question, sys_prompt, p_file
                    )
                    future_to_index[future] = idx

                for future in as_completed(future_to_index):
                    idx = future_to_index[future]
                    _, model_name, _, question, _, p_file = tasks[idx]

                    try:
                        response = future.result()
                    except Exception as e:
                        response = APIResponse(
                            question_number=question.number,
                            model_name=model_name,
                            raw_response="",
                            extracted_answer=None,
                            correct_answer=question.correct_answer,
                            is_correct=None,
                            timestamp=time.strftime("%Y-%m-%d %H:%M:%S"),
                            success=False,
                            error_message=f"Future error: {e}",
                            prompt_file=p_file
                        )

                    results[idx] = response
                    completed += 1

                    status = "O" if response.is_correct else ("X" if response.is_correct is False else "?")
                    print(f"[{completed}/{total}] {model_name} - {question.number}번 ({status})")

        except Exception as e:
            print(f"오류: {e}", file=sys.stderr)

        final_results = [r for r in results if r is not None]

        # 상세 요약 출력
        print(f"\n=== 상세 응답 요약 ===")
        for response in final_results:
            snippet = (response.raw_response or "")[:200]
            status = "O" if response.is_correct else ("X" if response.is_correct is False else "?")
            print(f"[{status}] {response.model_name} - {response.question_number}번 "
                  f"(추출: {response.extracted_answer}, 정답: {response.correct_answer})")
            if snippet:
                print(f"  응답: {snippet}")
            if response.error_message:
                print(f"  오류: {response.error_message}")

        return final_results

    def save_results(self, results: List[APIResponse], output_path: str,
                     merge: bool = False, dataset: str = "OAMCS"):
        """결과를 JSON 파일로 저장 (채점 요약 포함)"""
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        new_results_dicts = [asdict(r) for r in results]

        # 병합 모드: 기존 결과와 합치기
        if merge and output_file.exists():
            try:
                with open(output_file, 'r', encoding='utf-8') as f:
                    existing = json.load(f)
                existing_results = existing.get('results', [])

                # (model_name, question_number, prompt_file) 키로 인덱싱
                result_map = {}
                for r in existing_results:
                    key = (r['model_name'], r['question_number'], r.get('prompt_file'))
                    result_map[key] = r

                # 새 결과로 덮어쓰기 (같은 모델+문항+프롬프트는 새 결과가 우선)
                for r in new_results_dicts:
                    key = (r['model_name'], r['question_number'], r.get('prompt_file'))
                    result_map[key] = r

                all_results_dicts = list(result_map.values())
                merged_count = len(all_results_dicts) - len(new_results_dicts)
                print(f"\n병합: 기존 {len(existing_results)}건 + 신규 {len(new_results_dicts)}건 → 총 {len(all_results_dicts)}건")
            except (json.JSONDecodeError, Exception) as e:
                print(f"경고: 기존 파일 읽기 실패, 새 결과만 저장합니다: {e}")
                all_results_dicts = new_results_dicts
        else:
            all_results_dicts = new_results_dicts

        # 모델-프롬프트별 요약 생성 (병합된 전체 결과 기준)
        summary = {}
        for r in all_results_dicts:
            model_name = r['model_name']
            r_prompt = r.get('prompt_file')
            # 프롬프트가 있으면 "모델명 [프롬프트]", 없으면 모델명만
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
                    "estimated_cost_usd": 0.0
                }

            s = summary[summary_key]
            s["total"] += 1

            if r.get('is_correct') is True:
                s["correct"] += 1
            elif not r.get('success'):
                s["failed"] += 1
            elif r.get('extracted_answer') is None:
                s["no_answer"] += 1

            s["total_input_tokens"] += r.get('input_tokens') or 0
            s["total_output_tokens"] += r.get('output_tokens') or 0

        # 정답률 및 비용 계산
        for summary_key, s in summary.items():
            s["accuracy"] = round(s["correct"] / s["total"] * 100, 1) if s["total"] > 0 else 0.0

            # 비용 추정 (원래 모델명으로 price 조회)
            client = self.clients.get(s["model_name"])
            if client and client.config.price:
                price = client.config.price
                cost = (
                    s["total_input_tokens"] * price.get("input", 0)
                    + s["total_output_tokens"] * price.get("output", 0)
                ) / 1_000_000
                s["estimated_cost_usd"] = round(cost, 4)

        metadata = {
            "benchmark": dataset,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_questions": len(set(r['question_number'] for r in all_results_dicts)),
            "models_used": list(summary.keys()),
            "prompts_used": list(set(
                r.get('prompt_file') for r in all_results_dicts if r.get('prompt_file')
            ))
        }

        data = {
            "metadata": metadata,
            "summary": summary,
            "results": all_results_dicts
        }

        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

        print(f"\n결과 저장 완료: {output_file}")

        # 요약 출력
        print(f"\n=== 채점 요약 ===")
        for summary_key, s in summary.items():
            print(f"  {summary_key}: {s['correct']}/{s['total']} "
                  f"({s['accuracy']}%) "
                  f"[비용: ${s['estimated_cost_usd']:.4f}]")

        # 토큰 사용량 누적 저장
        self.save_token_usage(results)

    def save_token_usage(self, results: List[APIResponse]):
        """토큰 사용량을 별도 파일에 누적 저장"""
        token_file = self.config_path.parent / "token_usage.json"

        if token_file.exists():
            try:
                with open(token_file, 'r', encoding='utf-8') as f:
                    token_data = json.load(f)
            except (json.JSONDecodeError, Exception):
                token_data = {"models": {}}
        else:
            token_data = {"models": {}}

        for r in results:
            if not r.success:
                continue

            # 모델-프롬프트 조합 키
            if r.prompt_file:
                token_key = f"{r.model_name} [{Path(r.prompt_file).stem}]"
            else:
                token_key = r.model_name
            if token_key not in token_data["models"]:
                token_data["models"][token_key] = {
                    "total_input_tokens": 0,
                    "total_output_tokens": 0,
                    "total_tokens": 0,
                    "question_count": 0,
                    "last_updated": ""
                }

            m = token_data["models"][token_key]
            m["total_input_tokens"] += r.input_tokens or 0
            m["total_output_tokens"] += r.output_tokens or 0
            m["total_tokens"] += r.total_tokens or 0
            m["question_count"] += 1
            m["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")

        with open(token_file, 'w', encoding='utf-8') as f:
            json.dump(token_data, f, ensure_ascii=False, indent=2)


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='OAMCS 문제 API 자동 풀이 시스템')
    parser.add_argument('--config', default='config.json', help='설정 파일 경로')
    parser.add_argument('--models', nargs='+', help='사용할 모델 (미지정시 전체)')
    parser.add_argument('--questions', nargs='+', type=int, help='특정 문제 번호만 풀이')
    parser.add_argument('--dataset', choices=['full', 'default', 'hard', 'expert'],
                        help='서브데이터셋 선택 (미지정시 config의 problems_file 사용)')
    parser.add_argument('--output', default='results.json', help='결과 파일 경로')
    parser.add_argument('--prompt', help='시스템 프롬프트 파일 (파일명만 입력 시 prompts/ 폴더에서 자동 탐색)')
    parser.add_argument('--merge', action='store_true', help='기존 결과 파일에 병합 (덮어쓰기 대신)')
    parser.add_argument('--list-models', action='store_true', help='사용 가능한 모델 목록 표시')

    args = parser.parse_args()

    if not Path(args.config).exists():
        print(f"오류: 설정 파일을 찾을 수 없습니다: {args.config}")
        print("config.example.json을 복사하여 config.json을 만드세요.")
        return

    solver = OAMCSSolver(args.config)

    # 서브데이터셋 선택
    dataset_name = "OAMCS"
    if args.dataset:
        dataset_map = {
            'full': '문제 목록/OAMCS-Full.json',
            'default': '문제 목록/OAMCS-default.json',
            'hard': '문제 목록/OAMCS-hard.json',
            'expert': '문제 목록/OAMCS-expert.json',
        }
        solver.config['problems_file'] = dataset_map[args.dataset]
        dataset_name = f"OAMCS-{args.dataset}" if args.dataset != 'full' else "OAMCS"
        print(f"데이터셋: {dataset_name} ({solver.config['problems_file']})")

    if args.list_models:
        print("사용 가능한 모델:")
        for name in solver.clients.keys():
            print(f"  - {name}")
        return

    # 시스템 프롬프트 로드
    system_prompt = None
    if args.prompt:
        prompt_path = Path(args.prompt)
        # 파일명만 입력된 경우 prompts/ 폴더에서 찾기
        if not prompt_path.exists() and prompt_path.parent == Path('.'):
            prompt_path = Path('prompts') / prompt_path
        if not prompt_path.exists():
            print(f"오류: 프롬프트 파일을 찾을 수 없습니다: {args.prompt}")
            return
        system_prompt = prompt_path.read_text(encoding='utf-8').strip()
        print(f"시스템 프롬프트 로드: {prompt_path} ({len(system_prompt)}자)")

    try:
        results = solver.solve(args.models, args.questions,
                               system_prompt=system_prompt,
                               prompt_file=str(prompt_path) if args.prompt else None)
    except Exception as e:
        print(f"오류: {e}", file=sys.stderr)
        return

    if results:
        solver.save_results(results, args.output, merge=args.merge,
                            dataset=dataset_name)

    # 최종 요약
    total = len(results)
    successful = sum(1 for r in results if r.success)
    correct = sum(1 for r in results if r.is_correct)

    print(f"\n=== 최종 요약 ===")
    print(f"전체 요청: {total}")
    print(f"성공: {successful}")
    print(f"정답: {correct}")
    print(f"실패: {total - successful}")


if __name__ == '__main__':
    main()
