import argparse
import csv
import json
import math
import re
from fractions import Fraction
from pathlib import Path


NUM = r"(-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)"
NUM_NC = r"-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?"


def to_fraction(text):
    return Fraction(str(text))


def format_answer(value, question=""):
    if value.denominator == 1:
        return str(value.numerator)

    if "\u51e0\u5206\u4e4b\u51e0" in str(question):
        return f"{value.numerator}/{value.denominator}"

    as_float = float(value)
    rounded = round(as_float, 8)
    if abs(as_float - rounded) < 1e-10:
        return f"{rounded:.8f}".rstrip("0").rstrip(".")
    return f"{value.numerator}/{value.denominator}"


def normalize_answer(text):
    return str(text).strip().rstrip("%")


def apply_binary(left, right, op):
    if op == "\u548c":
        return left + right
    if op == "\u5dee":
        return left - right
    if op == "\u79ef":
        return left * right
    if op == "\u5546" and right != 0:
        return left / right
    return None


def solve_high_confidence(question):
    q = str(question).replace("\uff0c", ",").replace("\u3002", ".")

    # A与B的和乘C与D的差 / A与B的差除C与D的和
    match = re.search(
        NUM
        + r"\u4e0e"
        + NUM
        + r"\u7684(\u548c|\u5dee|\u79ef|\u5546)(\u4e58|\u9664\u4ee5|\u9664|\u52a0|\u51cf)"
        + NUM
        + r"\u4e0e"
        + NUM
        + r"\u7684(\u548c|\u5dee|\u79ef|\u5546)",
        q,
    )
    if match:
        a, b, c, d = map(
            to_fraction,
            [match.group(1), match.group(2), match.group(5), match.group(6)],
        )
        left = apply_binary(a, b, match.group(3))
        right = apply_binary(c, d, match.group(7))
        if left is not None and right is not None:
            middle = match.group(4)
            if middle == "\u4e58":
                return left * right
            if middle in {"\u9664", "\u9664\u4ee5"} and right != 0:
                return left / right
            if middle == "\u52a0":
                return left + right
            if middle == "\u51cf":
                return left - right

    # 每盒7.90元，50元最多可以买多少盒
    match = re.search(r"\u6bcf\D*?" + NUM + r"\u5143.*?" + NUM + r"\u5143\u6700\u591a\u53ef\u4ee5\u4e70\u591a\u5c11", q)
    if match:
        price = to_fraction(match.group(1))
        money = to_fraction(match.group(2))
        if price:
            return Fraction(math.floor(money / price), 1)

    # 9小时做27个，再做3小时全部做完，一共
    match = re.search(NUM + r"\u5c0f\u65f6\u505a" + NUM + r".*?\u518d\u505a" + NUM + r"\u5c0f\u65f6.*?\u4e00\u5171", q)
    if match:
        hours, amount, extra = map(to_fraction, match.groups())
        if hours:
            return amount / hours * (hours + extra)

    # 出售538只。上个月出售168只，本月出售228只，还剩
    match = re.search(r"\u51fa\u552e\D*?" + NUM + r".*?\u4e0a\u4e2a\u6708\u51fa\u552e" + NUM + r".*?\u672c\u6708\u51fa\u552e" + NUM + r".*?\u8fd8\u5269", q)
    if match:
        total, first, second = map(to_fraction, match.groups())
        return total - first - second

    # 平均每月交电费98元。去年一共
    match = re.search(r"\u5e73\u5747\u6bcf\u6708\D*?" + NUM + r".*?\u53bb\u5e74\u4e00\u5171", q)
    if match:
        return to_fraction(match.group(1)) * 12

    # 共320页，已看8天，每天19页，剩下7天，平均每天
    match = re.search(
        r"\u5171"
        + NUM
        + r"\u9875.*?\u770b\u4e86"
        + NUM
        + r"\u5929.*?\u6bcf\u5929\u770b"
        + NUM
        + r"\u9875.*?\u5269\u4e0b.*?"
        + NUM
        + r"\u5929.*?\u5e73\u5747\u6bcf\u5929",
        q,
    )
    if match:
        total, days, per_day, left_days = map(to_fraction, match.groups())
        if left_days:
            return (total - days * per_day) / left_days

    # 长18，宽15，剪最大正方形，余下长方形周长
    match = re.search(r"\u957f" + NUM + r".*?\u5bbd" + NUM + r".*?\u6700\u5927.*?\u6b63\u65b9\u5f62.*?\u4f59\u4e0b.*?\u5468\u957f", q)
    if match:
        length, width = map(to_fraction, match.groups())
        return 2 * min(length, width) + 2 * abs(length - width)

    # 竹竿长4.7，入泥0.6，露出0.8，水塘深
    match = re.search(r"\u957f" + NUM + r".*?\u5165\u6ce5.*?" + NUM + r".*?\u9732\u51fa.*?" + NUM + r".*?\u6df1", q)
    if match:
        total, mud, exposed = map(to_fraction, match.groups())
        return total - mud - exposed

    # 周长34，宽比长少5，面积
    match = re.search(r"\u5468\u957f" + NUM + r".*?\u5bbd\u6bd4\u957f\u5c11" + NUM + r".*?\u9762\u79ef", q)
    if match:
        perimeter, diff = map(to_fraction, match.groups())
        length = (perimeter / 2 + diff) / 2
        width = length - diff
        return length * width

    # 十月份25万元，比九月份增加5万元，增加百分之几
    match = re.search(r"\u5341\u6708\u4efd\u8425\u4e1a\u989d\u662f" + NUM + r".*?\u6bd4\u4e5d\u6708\u4efd\u589e\u52a0" + NUM + r".*?\u767e\u5206\u4e4b\u51e0", q)
    if match:
        current, increase = map(to_fraction, match.groups())
        original = current - increase
        if original:
            return increase / original * 100

    # 女生123人，男生78人，数学培训是艺术培训的2倍
    match = re.search(r"\u5973\u751f\u6709" + NUM + r".*?\u7537\u751f" + NUM + r".*?\u662f\u827a\u672f\u57f9\u8bad\u7684" + NUM + r"\u500d", q)
    if match:
        female, male, multiple = map(to_fraction, match.groups())
        return (female + male) * multiple

    # 第一天全长3/20，第二天1/5，第三天等于前两天总和，还剩几分之几
    match = re.search(
        r"\u7b2c\u4e00\u5929.*?\u5168\u957f\u7684("
        + NUM_NC
        + r").*?\u7b2c\u4e8c\u5929.*?\u5168\u957f\u7684("
        + NUM_NC
        + r").*?\u7b2c\u4e09\u5929.*?\u524d\u4e24\u5929.*?\u603b\u548c.*?\u8fd8\u5269.*?\u51e0\u5206\u4e4b\u51e0",
        q,
    )
    if match:
        first, second = map(to_fraction, match.groups())
        return 1 - 2 * (first + second)

    # 长20米，每天铺2米，已铺7天，还要铺多少天
    match = re.search(r"\u957f" + NUM + r".*?\u6bcf\u5929\u94fa" + NUM + r".*?\u5df2\u94fa\u4e86" + NUM + r"\u5929.*?\u8fd8\u8981\u94fa\u591a\u5c11\u5929", q)
    if match:
        total, per_day, days_done = map(to_fraction, match.groups())
        if per_day:
            return Fraction(math.ceil((total - per_day * days_done) / per_day), 1)

    return None


def read_submit(path):
    if not path or not Path(path).exists():
        return {}
    with Path(path).open("r", encoding="utf-8", newline="") as file:
        return {str(row[0]): row[1] for row in csv.reader(file) if len(row) >= 2}


def evaluate(train_file):
    data = json.loads(Path(train_file).read_text(encoding="utf-8"))
    hit = 0
    correct = 0
    bad = []
    for row in data:
        value = solve_high_confidence(row.get("question", ""))
        if value is None:
            continue
        hit += 1
        pred = format_answer(value, row.get("question", ""))
        gold = normalize_answer(row.get("answer", ""))
        if pred == gold:
            correct += 1
        elif len(bad) < 20:
            bad.append((row.get("id"), row.get("question"), pred, row.get("answer")))

    accuracy = correct / hit if hit else 0
    coverage = hit / len(data) if data else 0
    print(f"rule_hit={hit} rule_correct={correct} rule_accuracy={accuracy:.4f} coverage={coverage:.4f}")
    for item in bad:
        print("BAD", item)


def write_hybrid(test_file, base_submit, output_file):
    test_data = json.loads(Path(test_file).read_text(encoding="utf-8"))
    base = read_submit(base_submit)
    rule_hits = 0

    with Path(output_file).open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        for row in test_data:
            row_id = str(row["id"])
            value = solve_high_confidence(row.get("question", ""))
            if value is None:
                answer = base.get(row_id, "")
            else:
                answer = format_answer(value, row.get("question", ""))
                rule_hits += 1
            writer.writerow([row["id"], answer])

    print(f"wrote={len(test_data)} rule_hits={rule_hits} fallback={len(test_data) - rule_hits}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-file", default="test.json")
    parser.add_argument("--base-submit", default="submit.csv")
    parser.add_argument("--output-file", default="submit_hybrid.csv")
    parser.add_argument("--eval-train", action="store_true")
    parser.add_argument("--train-file", default="train.json")
    args = parser.parse_args()

    if args.eval_train:
        evaluate(args.train_file)
    else:
        write_hybrid(args.test_file, args.base_submit, args.output_file)


if __name__ == "__main__":
    main()
