import json
from itertools import product


INSTRUCTION = "Answer the customer's question according to TechNova Electronics policies."


def load_json(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, file_path):
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def generate_dataset(policies, questions, answers):

    dataset = []

    for key in policies:

        if key not in questions:
            continue

        if key not in answers:
            continue

        policy = policies[key]

        question_list = questions[key]

        answer_list = answers[key]

        for question, answer_template in product(question_list, answer_list):

            answer = answer_template.format(**policies)

            dataset.append(
                {
                    "instruction": INSTRUCTION,
                    "input": question,
                    "output": answer
                }
            )

    return dataset


def remove_duplicates(dataset):

    unique_examples = []

    seen = set()

    for example in dataset:

        key = (
            example["instruction"],
            example["input"],
            example["output"]
        )

        if key not in seen:

            seen.add(key)

            unique_examples.append(example)

    return unique_examples


def main():

    policies = load_json("data/raw/company_policies.json")

    questions = load_json("data/raw/question_templates.json")

    answers = load_json("data/raw/answer_templates.json")

    dataset = generate_dataset(
        policies,
        questions,
        answers
    )

    dataset = remove_duplicates(dataset)

    save_json(
        dataset,
        "data/processed/dataset.json"
    )

    print("=" * 50)
    print("Dataset Generated Successfully")
    print("=" * 50)
    print(f"Total Examples : {len(dataset)}")


if __name__ == "__main__":
    main()