from __future__ import annotations

import argparse
from pathlib import Path

from junior_vocab_agent import (
    OpenAIChatRewriter,
    SentenceTransformerEmbeddingProvider,
    configure_logging,
    detect_oov_words_via_api,
    load_or_build_vocab_vector_store,
    load_vocab_by_level,
    normalize_input_text,
    optimize_to_junior_vocab,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the vocabulary optimization demo.")
    parser.add_argument("--vocab-level", default="junior", help="junior/high/cet4 or 1/2/3")
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--retry-top-n-increment", type=int, default=5)
    parser.add_argument("--retry-temperature-increment", type=float, default=0.2)
    parser.add_argument("--max-temperature", type=float, default=1.0)
    parser.add_argument(
        "--oov-ratio-threshold",
        type=float,
        default=0.05,
        help="Treat text as compliant when remaining OOV words / original word count is at or below this ratio.",
    )
    parser.add_argument("--oov-detector-mode", choices=("api", "local"), default="api")
    parser.add_argument("--rebuild-index", action="store_true", help="Rebuild embeddings and FAISS index.")
    parser.add_argument("--model-name", default="gpt-5.2")
    parser.add_argument(
        "--embedding-model",
        required=True,
        help="Local SentenceTransformer model path under models/jinaai.",
    )
    parser.add_argument("--log-level", default="info", choices=("debug", "info", "warning", "error"))
    parser.add_argument("--bus-key", default="sPoMDqvUMHdZDyjbrjDuFgve")
    parser.add_argument(
        "--oov-words",
        nargs="*",
        default=(),
        help="Provided out-of-scope words. Supports spaces or commas, for example: --oov-words purchased significant",
    )
    parser.add_argument(
        "--text",
        default="Last weekend, I purchased a useful dictionary and participated in a significant activity.",
    )
    parser.add_argument(
        "--task-prompt",
        default="Write a junior middle school English composition about last weekend.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configure_logging(args.log_level)
    base_dir = Path(__file__).resolve().parent
    top_n = args.top_n
    vocab_level = args.vocab_level
    embedding_model = args.embedding_model

    vocab_index = load_vocab_by_level(base_dir, vocab_level)
    embedding_provider = SentenceTransformerEmbeddingProvider(
        model_name_or_path=embedding_model,
        use_recommended_gpu_kwargs=False,
        device="cpu",
    )
    vector_store = load_or_build_vocab_vector_store(
        vocab_index=vocab_index,
        embedding_provider=embedding_provider,
        store_dir=base_dir / f".{vocab_level}_vocab_cache",
        rebuild=args.rebuild_index,
    )
    llm_rewriter = OpenAIChatRewriter(bus_key=args.bus_key, model_name=args.model_name, temperature=args.temperature)

    text = normalize_input_text(args.text)
    print(f"Loaded allowed words: {len(vocab_index)}")
    print(f"Vocabulary level: {vocab_level}")
    print(f"Retrieval top_n: {top_n}")
    print(f"OOV ratio threshold: {args.oov_ratio_threshold:.2%}")
    print(f"LLM temperature: {args.temperature}")
    print(f"Retry top_n increment: {args.retry_top_n_increment}")
    print(f"Retry temperature increment: {args.retry_temperature_increment}")
    print(f"Max temperature: {args.max_temperature}")
    print(f"Rebuild index: {args.rebuild_index}")
    print(f"LLM model: {args.model_name}")
    print(f"Embedding model: {embedding_model}")
    provided_oov_words = _parse_oov_words(args.oov_words)
    if provided_oov_words:
        print("Provided OOV:")
        for word in provided_oov_words:
            print(f"- {word}")
    else:
        print("Initial OOV:")
        if args.oov_detector_mode == "api":
            initial_hits = detect_oov_words_via_api(text, vocab_level)
        else:
            from junior_vocab_agent import detect_oov_words

            initial_hits = detect_oov_words(text, vocab_index)
        for hit in initial_hits:
            print(f"- {hit.token} -> candidates: {hit.lemma_candidates}, pos: {hit.pos_guess}")

    result = optimize_to_junior_vocab(
        task_prompt=args.task_prompt,
        draft_text=text,
        vocab_index=vocab_index,
        embedding_provider=embedding_provider,
        llm_rewriter=llm_rewriter,
        max_rounds=args.max_rounds,
        oov_ratio_threshold=args.oov_ratio_threshold,
        top_n=top_n,
        retry_top_n_increment=args.retry_top_n_increment,
        retry_temperature_increment=args.retry_temperature_increment,
        max_temperature=args.max_temperature,
        vector_store=vector_store,
        vocab_level=vocab_level,
        oov_detector_mode=args.oov_detector_mode,
        provided_oov_words=provided_oov_words,
    )
    print("\nOptimization rounds:")
    for optimize_round in result.rounds:
        print(f"Round {optimize_round.round_index}:")
        print("OOV words:")
        for hit in optimize_round.oov_hits:
            print(f"- {hit.token}")
        print("Retrieved candidates:")
        for word, candidates in optimize_round.candidates_by_word.items():
            candidate_words = ", ".join(candidate.word for candidate in candidates)
            print(f"- {word}: {candidate_words}")
        print("Rewritten text:")
        print(optimize_round.output_text)
        print()

    print("\nFinal text:")
    print(result.final_text)
    print(f"Compliant: {result.is_compliant}")
    print(f"Stopped reason: {result.stopped_reason}")
    if result.remaining_oov_hits:
        print("Remaining OOV:")
        for hit in result.remaining_oov_hits:
            print(f"- {hit.token}")


def _parse_oov_words(values: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    words: list[str] = []
    seen: set[str] = set()
    for value in values:
        for word in value.split(","):
            word = word.strip()
            key = word.lower()
            if word and key not in seen:
                seen.add(key)
                words.append(word)
    return tuple(words)


if __name__ == "__main__":
    main()
