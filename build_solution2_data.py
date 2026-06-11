import argparse
import json
import math
import random
import re
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from collections import Counter, defaultdict


DEFAULT_INSTRUCTION = (
    "\u8fd9\u662f\u5c0f\u5b66\u6570\u5b661-6\u5e74\u7ea7\u7684\u6821\u5185\u9898\u76ee\u3002"
    "\u8bf7\u7ed9\u51fa\u7b80\u8981\u89e3\u9898\u6b65\u9aa4\uff0c"
    "\u5e76\u5728\u6700\u540e\u4e00\u884c\u4e25\u683c\u5199\u6210"
    "\u201c\u6700\u7ec8\u7b54\u6848\uff1a<\u6570\u5b57>\u201d\uff0c"
    "\u4e0d\u8981\u5e26\u5355\u4f4d\u3002"
)


NUMBER_RE = re.compile(r"\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?%?")


def normalize_question(question):
    if isinstance(question, list):
        question = "".join(str(part) for part in question)
    return str(question).strip().strip("\"'\u201c\u201d")


def normalize_answer(answer):
    if answer is None:
        return None
    text = str(answer).strip()
    return text or None


def template_question(question):
    return NUMBER_RE.sub("<n>", question)


def parse_number(text):
    text = text.strip()
    percent = text.endswith("%")
    if percent:
        text = text[:-1]
    if "/" in text:
        left, right = text.split("/", 1)
        value = Fraction(left) / Fraction(right)
    else:
        value = Fraction(text)
    return value / 100 if percent else value


def extract_numbers(question):
    values = []
    tokens = []
    for match in NUMBER_RE.finditer(question):
        token = match.group(0)
        try:
            values.append(parse_number(token))
            tokens.append(token)
        except (ValueError, ZeroDivisionError):
            continue
    return values, tokens


def parse_answer(answer):
    try:
        return parse_number(answer)
    except (ValueError, ZeroDivisionError):
        return None


def format_fraction(value):
    if value.denominator == 1:
        return str(value.numerator)
    as_float = float(value)
    rounded = round(as_float, 8)
    if abs(as_float - rounded) < 1e-10:
        text = f"{rounded:.8f}".rstrip("0").rstrip(".")
        return text
    return f"{value.numerator}/{value.denominator}"


def eval_expr(expr, numbers):
    try:
        kind = expr[0]
        if kind == "x":
            return numbers[expr[1]]
        if kind == "ceildiv":
            left = numbers[expr[1]]
            right = numbers[expr[2]]
            if right == 0:
                return None
            return Fraction(math.ceil(left / right), 1)

        op, left_expr, right_expr = expr[1], expr[2], expr[3]
        left = eval_expr(left_expr, numbers)
        right = eval_expr(right_expr, numbers)
        if left is None or right is None:
            return None
        if op == "+":
            return left + right
        if op == "-":
            return left - right
        if op == "*":
            return left * right
        if op == "/":
            if right == 0:
                return None
            return left / right
    except (OverflowError, ZeroDivisionError):
        return None
    return None


def expr_complexity(expr):
    if expr[0] == "x":
        return 1
    if expr[0] == "ceildiv":
        return 2
    return 1 + expr_complexity(expr[2]) + expr_complexity(expr[3])


def expr_uses(expr):
    if expr[0] == "x":
        return {expr[1]}
    if expr[0] == "ceildiv":
        return {expr[1], expr[2]}
    return expr_uses(expr[2]) | expr_uses(expr[3])


def expr_to_text(expr, tokens):
    if expr[0] == "x":
        return tokens[expr[1]]
    if expr[0] == "ceildiv":
        return f"ceil({tokens[expr[1]]}/{tokens[expr[2]]})"
    op = expr[1]
    left = expr_to_text(expr[2], tokens)
    right = expr_to_text(expr[3], tokens)
    return f"({left}{op}{right})"


@lru_cache(maxsize=None)
def generate_exprs(number_count):
    @lru_cache(maxsize=None)
    def gen_range(start, end):
        if end - start == 1:
            return (("x", start),)
        out = []
        for split in range(start + 1, end):
            for left in gen_range(start, split):
                for right in gen_range(split, end):
                    for op in ["+", "-", "*", "/"]:
                        out.append(("op", op, left, right))
        return tuple(out)

    exprs = []
    for start in range(number_count):
        for end in range(start + 1, number_count + 1):
            exprs.extend(gen_range(start, end))

    for i in range(number_count):
        for j in range(number_count):
            if i == j:
                continue
            exprs.append(("ceildiv", i, j))
            for op in ["+", "-", "*", "/"]:
                exprs.append(("op", op, ("x", i), ("x", j)))

    deduped = []
    seen = set()
    for expr in exprs:
        key = repr(expr)
        if key in seen or expr_complexity(expr) > 9:
            continue
        seen.add(key)
        deduped.append(expr)

    deduped.sort(key=lambda item: (-len(expr_uses(item)), expr_complexity(item), len(repr(item))))
    return tuple(deduped[:350])


def infer_expression(numbers, tokens, answer):
    if answer is None or not numbers or len(numbers) > 5:
        return None

    candidates = []
    for expr in generate_exprs(len(numbers)):
        value = eval_expr(expr, tuple(numbers))
        if value == answer:
            candidates.append(expr)

    if not candidates:
        return None

    full_use = [expr for expr in candidates if len(expr_uses(expr)) == len(numbers)]
    if not full_use:
        return None
    candidates = full_use

    candidates.sort(
        key=lambda expr: (
            -len(expr_uses(expr)),
            expr_complexity(expr),
            len(expr_to_text(expr, tokens)),
        )
    )
    return candidates[0]


def build_cot_answer(question, answer):
    numbers, tokens = extract_numbers(question)
    answer_value = parse_answer(answer)
    expr = infer_expression(numbers, tokens, answer_value)

    if expr is not None:
        formula = expr_to_text(expr, tokens)
        return (
            "\u89e3\u9898\u6b65\u9aa4\uff1a"
            f"\u5173\u952e\u6570\u91cf\u4e3a{', '.join(tokens)}\uff0c"
            f"\u5217\u5f0f{formula}\uff0c"
            f"\u8ba1\u7b97\u5f97{formula}={answer}\u3002"
            f"\u6700\u7ec8\u7b54\u6848\uff1a{answer}"
        )

    return (
        "\u89e3\u9898\u6b65\u9aa4\uff1a"
        "\u6839\u636e\u9898\u610f\u6574\u7406\u6570\u91cf\u5173\u7cfb\u5e76\u8ba1\u7b97\uff0c"
        f"\u5f97\u5230\u7ed3\u679c{answer}\u3002"
        f"\u6700\u7ec8\u7b54\u6848\uff1a{answer}"
    )


def replace_numbers(question, new_tokens):
    iterator = iter(new_tokens)

    def repl(_match):
        return str(next(iterator))

    return NUMBER_RE.sub(repl, question)


def random_token_like(token):
    if "/" in token:
        denominator = random.randint(2, 12)
        numerator = random.randint(1, denominator - 1)
        return f"{numerator}/{denominator}"
    if "." in token:
        digits = len(token.rsplit(".", 1)[1].rstrip("%"))
        scale = 10 ** min(max(digits, 1), 2)
        value = random.randint(1, 200 * scale) / scale
        return f"{value:.{min(max(digits, 1), 2)}f}".rstrip("0").rstrip(".")
    return str(random.randint(2, 200))


def collect_formula_rows(raw_data):
    rows = []
    for row in raw_data:
        question = normalize_question(row.get("question", ""))
        answer = normalize_answer(row.get("answer"))
        if not question or answer is None:
            continue
        numbers, tokens = extract_numbers(question)
        answer_value = parse_answer(answer)
        expr = infer_expression(numbers, tokens, answer_value)
        if expr is None or not tokens:
            continue
        rows.append(
            {
                "row": row,
                "question": question,
                "answer": answer,
                "answer_value": answer_value,
                "numbers": numbers,
                "tokens": tokens,
                "template": template_question(question),
                "expr": expr,
            }
        )
    return rows


def validated_template_expressions(formula_rows, min_count, min_accuracy):
    by_template = defaultdict(list)
    for item in formula_rows:
        by_template[item["template"]].append(item)

    selected = {}
    for template, items in by_template.items():
        if len(items) < min_count:
            continue

        candidate_exprs = Counter(repr(item["expr"]) for item in items)
        best = None
        for expr_key, _count in candidate_exprs.most_common():
            expr = next(item["expr"] for item in items if repr(item["expr"]) == expr_key)
            correct = 0
            checked = 0
            for item in items:
                value = eval_expr(expr, tuple(item["numbers"]))
                if value is None:
                    continue
                checked += 1
                if value == item["answer_value"]:
                    correct += 1
            if checked < min_count:
                continue
            accuracy = correct / checked
            candidate = (accuracy, correct, checked, expr)
            if best is None or candidate[:3] > best[:3]:
                best = candidate

        if best is not None and best[0] >= min_accuracy:
            selected[template] = best[3]

    return selected


def build_augmented_examples(
    raw_data,
    augment_per_formula,
    min_template_count,
    min_template_accuracy,
):
    examples = []
    if augment_per_formula <= 0:
        return examples

    formula_rows = collect_formula_rows(raw_data)
    selected_exprs = validated_template_expressions(
        formula_rows,
        min_template_count,
        min_template_accuracy,
    )

    for item in formula_rows:
        expr = selected_exprs.get(item["template"])
        if expr is None:
            continue
        question = item["question"]
        tokens = item["tokens"]
        row = item["row"]
        for index in range(augment_per_formula):
            for _attempt in range(40):
                new_tokens = [random_token_like(token) for token in tokens]
                try:
                    new_numbers = [parse_number(token) for token in new_tokens]
                except (ValueError, ZeroDivisionError):
                    continue
                new_answer_value = eval_expr(expr, tuple(new_numbers))
                if new_answer_value is None:
                    continue
                if abs(new_answer_value) > 1000000 or new_answer_value.denominator > 100000:
                    continue
                new_answer = format_fraction(new_answer_value)
                new_question = replace_numbers(question, new_tokens)
                examples.append(
                    {
                        "id": f"{row.get('id', len(examples))}_aug_{index}",
                        "question": new_question,
                        "answer": build_cot_answer(new_question, new_answer),
                        "instruction": DEFAULT_INSTRUCTION,
                        "source": "numeric_augmented_formula_cot",
                    }
                )
                break

    return examples


def build_examples(raw_data, only_formula):
    examples = []
    formula_count = 0

    for row in raw_data:
        question = normalize_question(row.get("question", ""))
        answer = normalize_answer(row.get("answer"))
        if not question or answer is None:
            continue

        numbers, tokens = extract_numbers(question)
        expr = infer_expression(numbers, tokens, parse_answer(answer))
        if only_formula and expr is None:
            continue
        if expr is not None:
            formula_count += 1

        examples.append(
            {
                "id": str(row.get("id", len(examples))),
                "question": question,
                "answer": build_cot_answer(question, answer),
                "instruction": DEFAULT_INSTRUCTION,
                "source": "formula_cot" if expr is not None else "answer_conditioned_cot",
            }
        )

    return examples, formula_count


def filter_validated_examples(examples, raw_data, min_template_count, min_template_accuracy):
    formula_rows = collect_formula_rows(raw_data)
    selected_templates = set(
        validated_template_expressions(
            formula_rows,
            min_template_count,
            min_template_accuracy,
        )
    )
    if not selected_templates:
        return []

    filtered = []
    for example in examples:
        if example.get("source") != "formula_cot":
            continue
        if template_question(example["question"]) in selected_templates:
            filtered.append(example)
    return filtered


def main():
    parser = argparse.ArgumentParser(
        description="Build scheme-2 CoT SFT data from the original math training set."
    )
    parser.add_argument("--input", default="train.json")
    parser.add_argument("--output", default="train_solution2.json")
    parser.add_argument(
        "--only-formula",
        action="store_true",
        help="Keep only examples where a numeric equation can be inferred from the label.",
    )
    parser.add_argument(
        "--formula-first",
        action="store_true",
        help="Put inferred-equation CoT examples before fallback examples.",
    )
    parser.add_argument(
        "--validated-only",
        action="store_true",
        help="Keep only examples whose numeric template has a validated formula across train variants.",
    )
    parser.add_argument(
        "--augment-per-formula",
        type=int,
        default=0,
        help="Create this many numeric-perturbation examples for every inferred-equation example.",
    )
    parser.add_argument(
        "--min-template-count",
        type=int,
        default=2,
        help="Only augment templates with at least this many formula-inferred examples.",
    )
    parser.add_argument(
        "--min-template-accuracy",
        type=float,
        default=0.8,
        help="Only augment templates whose selected formula solves this fraction of matching train examples.",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=0,
        help="Optionally cap the final dataset size after shuffling. 0 means no cap.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    with Path(args.input).open("r", encoding="utf-8") as file:
        raw_data = json.load(file)

    examples, formula_count = build_examples(raw_data, args.only_formula)
    if args.validated_only:
        examples = filter_validated_examples(
            examples,
            raw_data,
            args.min_template_count,
            args.min_template_accuracy,
        )
    augmented = build_augmented_examples(
        raw_data,
        args.augment_per_formula,
        args.min_template_count,
        args.min_template_accuracy,
    )
    examples.extend(augmented)
    if args.formula_first:
        examples.sort(key=lambda item: item["source"] != "formula_cot")
    else:
        random.shuffle(examples)

    if args.max_examples and len(examples) > args.max_examples:
        examples = examples[: args.max_examples]

    with Path(args.output).open("w", encoding="utf-8") as file:
        json.dump(examples, file, ensure_ascii=False, indent=2)

    print(
        f"Wrote {len(examples)} examples to {args.output}; "
        f"{formula_count} original examples include inferred equations; "
        f"{len(augmented)} augmented examples."
    )


if __name__ == "__main__":
    main()
