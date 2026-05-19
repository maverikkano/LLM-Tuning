"""
LLM Benchmark Runner
====================
Sends 20 prompts to a running vLLM server and records response + timing.

Usage:
    python benchmark.py                       # runs all 20 prompts
    python benchmark.py --prompt-ids 1 2 3    # run specific prompts by ID
    python benchmark.py --dry-run             # print prompts without calling API
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()

VLLM_BASE_URL = os.environ["VLLM_BASE_URL"]
VLLM_API_KEY = os.environ.get("VLLM_API_KEY", "token-placeholder")
CURRENT_MODEL = os.environ["CURRENT_MODEL"]

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# ---------------------------------------------------------------------------
# Prompt catalogue — mirrors benchmark_prompts.md
# ---------------------------------------------------------------------------

PROMPTS: list[dict] = [
    # ── Task 1: Summarize News Articles ──────────────────────────────────
    {
        "id": "P01",
        "task": "summarize",
        "text": (
            "Summarize the following news article in 2-3 sentences:\n\n"
            '"The European Central Bank raised interest rates by 25 basis points on Thursday, '
            "bringing its key deposit rate to 4%, the highest level in over two decades. ECB "
            "President Christine Lagarde signaled that the bank may pause further hikes as "
            "inflation shows signs of easing, though she stressed that rates would remain "
            "restrictive for as long as necessary. The decision was widely expected by markets, "
            'which had priced in a roughly 70% chance of the increase ahead of the announcement."'
        ),
    },
    {
        "id": "P02",
        "task": "summarize",
        "text": (
            "Summarize the following news article in 2-3 sentences:\n\n"
            '"NASA\'s Perseverance rover has collected its 23rd rock sample on Mars, scientists '
            "announced Monday, marking a key milestone in the Mars Sample Return mission. The "
            "sample, drilled from a region called Jezero Crater's delta, is believed to contain "
            "organic compounds that could indicate past microbial life. The samples are expected "
            'to be returned to Earth no earlier than 2033 via a joint NASA-ESA retrieval mission."'
        ),
    },
    {
        "id": "P03",
        "task": "summarize",
        "text": (
            "Summarize the following news article in 2-3 sentences:\n\n"
            '"Apple reported quarterly earnings that beat Wall Street expectations, with revenue '
            "of $94.8 billion driven largely by strong iPhone 15 sales and record services "
            "revenue of $23.2 billion. CEO Tim Cook highlighted growth in emerging markets, "
            "particularly India, as a key driver. However, Mac and iPad sales declined "
            "year-over-year, and the company gave a cautious revenue outlook for the next quarter "
            'amid macroeconomic headwinds."'
        ),
    },
    {
        "id": "P04",
        "task": "summarize",
        "text": (
            "Summarize the following news article in 2-3 sentences:\n\n"
            '"A magnitude 6.4 earthquake struck coastal Japan early Tuesday morning, triggering '
            "brief tsunami warnings along the northeastern coast that were later lifted. "
            "Authorities reported at least 12 injuries and significant damage to infrastructure "
            "in the Ishikawa Prefecture, with several roads rendered impassable. Japan's "
            "meteorological agency said aftershocks were likely over the coming days and urged "
            'residents to remain vigilant."'
        ),
    },
    {
        "id": "P05",
        "task": "summarize",
        "text": (
            "Summarize the following news article in 2-3 sentences:\n\n"
            '"The United Nations climate summit COP29 concluded with an agreement for wealthy '
            "nations to provide $300 billion annually in climate finance to developing countries "
            "by 2035, a figure critics called woefully insufficient. The deal, reached after days "
            "of tense negotiations, also includes provisions for a new carbon credit trading "
            "system. Several small island nations walked out of talks, calling the pledged amounts "
            '\'a death sentence\' given accelerating sea-level rise."'
        ),
    },
    {
        "id": "P06",
        "task": "summarize",
        "text": (
            "Summarize the following news article in 2-3 sentences:\n\n"
            '"OpenAI announced a new partnership with the U.S. Department of Defense to provide '
            "AI tools for non-combat applications including logistics optimization and "
            "administrative tasks. The deal marks a reversal of the company's earlier policy "
            "restricting military use of its technology. Critics, including several OpenAI "
            "researchers, expressed concern that the partnership blurs lines around responsible "
            'AI deployment."'
        ),
    },
    {
        "id": "P07",
        "task": "summarize",
        "text": (
            "Summarize the following news article in 2-3 sentences:\n\n"
            '"Germany slipped into a technical recession after GDP contracted 0.3% in the second '
            "quarter, following a 0.5% drop in the first quarter, according to data released by "
            "the federal statistics office. The downturn is attributed to weak industrial output, "
            "high energy costs, and declining demand from China, Germany's largest trading "
            "partner. The government has unveiled a €7 billion investment package aimed at "
            "reviving the economy, though economists say structural reforms are also needed.\""
        ),
    },
    {
        "id": "P08",
        "task": "summarize",
        "text": (
            "Summarize the following news article in 2-3 sentences:\n\n"
            '"Scientists have developed a new mRNA vaccine candidate for tuberculosis that showed '
            "a 73% efficacy rate in early-stage trials, potentially representing the first major "
            "TB vaccine advance in a century. The candidate, developed by a consortium of "
            "researchers at Oxford and the Serum Institute of India, targets drug-resistant "
            "strains of the bacterium. TB kills approximately 1.3 million people per year, "
            'making it one of the world\'s deadliest infectious diseases."'
        ),
    },
    {
        "id": "P09",
        "task": "summarize",
        "text": (
            "Summarize the following news article in 2-3 sentences:\n\n"
            '"Amazon Web Services announced a $10 billion investment to expand data center '
            "capacity across Southeast Asia, with Singapore and Malaysia as the primary hubs. "
            "The investment is driven by surging demand for cloud computing and AI infrastructure "
            "in the region. Local governments welcomed the announcement, citing job creation and "
            "digital economy growth, though environmental groups raised concerns about energy "
            'consumption and water usage by the facilities."'
        ),
    },
    {
        "id": "P10",
        "task": "summarize",
        "text": (
            "Summarize the following news article in 2-3 sentences:\n\n"
            '"The U.S. Food and Drug Administration granted full approval to Leqembi, an '
            "Alzheimer's drug developed by Eisai and Biogen, making it only the second therapy "
            "ever approved to slow cognitive decline in the disease. The drug works by clearing "
            "amyloid plaques from the brain and showed an 18% slowing of decline in clinical "
            "trials. The approval comes with a boxed warning for brain swelling and bleeding, "
            'side effects that affected a subset of trial participants."'
        ),
    },
    # ── Task 2: Extract Structured Data ──────────────────────────────────
    {
        "id": "P11",
        "task": "extract",
        "text": (
            "Extract the following fields from the job posting below and return them as JSON: "
            "job_title, company, location, salary_range, required_experience_years, key_skills (list).\n\n"
            '"We\'re hiring a Senior Backend Engineer at DataFlow Inc., based in Austin, TX '
            "(hybrid). The role offers a salary between $140,000 and $170,000 per year. "
            "Candidates must have at least 5 years of experience in backend development. We're "
            "looking for strong Python skills, experience with Kafka and distributed systems, "
            'familiarity with AWS, and prior work with PostgreSQL or similar databases."'
        ),
    },
    {
        "id": "P12",
        "task": "extract",
        "text": (
            "Extract the following fields from the product review below and return them as JSON: "
            "product_name, rating (out of 5), pros (list), cons (list), would_recommend (boolean).\n\n"
            '"I\'ve been using the Sony WH-1000XM5 headphones for three months now. I\'d give '
            "them a 4 out of 5. The noise cancellation is incredible and the 30-hour battery "
            "life is fantastic for travel. Sound quality is warm and rich. On the downside, the "
            "ear cups get uncomfortable after 2-3 hours and the headband feels a bit plasticky "
            "for the price. Overall yes, I'd recommend them to anyone who travels frequently.\""
        ),
    },
    {
        "id": "P13",
        "task": "extract",
        "text": (
            "Extract the following fields from the event announcement below and return them as JSON: "
            "event_name, date, time, venue, city, ticket_price_usd, performer_names (list).\n\n"
            '"Join us for Jazz Under the Stars on Saturday, August 17th at 7:30 PM. The event '
            "will be held at Riverside Amphitheater in New Orleans. Tickets are $45 per person. "
            "This year's lineup features Marcus Miller, Esperanza Spalding, and Kamasi Washington "
            'for an unforgettable evening of live jazz."'
        ),
    },
    {
        "id": "P14",
        "task": "extract",
        "text": (
            "Extract the following fields from the medical record excerpt below and return them as JSON: "
            "patient_age, diagnosis (list), prescribed_medications (list), follow_up_date.\n\n"
            '"Patient is a 54-year-old male presenting with Type 2 Diabetes Mellitus and '
            "hypertension. He has been prescribed Metformin 1000mg twice daily and Lisinopril "
            '10mg once daily. A follow-up appointment has been scheduled for March 15, 2025."'
        ),
    },
    {
        "id": "P15",
        "task": "extract",
        "text": (
            "Extract the following fields from the real estate listing below and return them as JSON: "
            "address, price_usd, bedrooms, bathrooms, square_feet, year_built, features (list).\n\n"
            '"For sale: 142 Maple Grove Drive, Denver, CO 80203. Listed at $625,000. This '
            "charming 4-bedroom, 2.5-bathroom home spans 2,100 square feet and was built in "
            "1998. Features include a renovated kitchen, hardwood floors throughout, a two-car "
            'garage, and a large backyard with a deck."'
        ),
    },
    {
        "id": "P16",
        "task": "extract",
        "text": (
            "Extract the following fields from the news article snippet below and return them as JSON: "
            "companies_involved (list), deal_type, deal_value_usd, announced_date, key_reason.\n\n"
            '"Microsoft announced on October 3, 2024, that it would acquire Inflection AI in a '
            "deal valued at approximately $650 million. The acquisition is structured as a "
            "licensing and talent acquisition agreement. Microsoft cited Inflection's proprietary "
            "conversational AI models and its team of top researchers as the primary motivation "
            'for the deal."'
        ),
    },
    {
        "id": "P17",
        "task": "extract",
        "text": (
            "Extract the following fields from the invoice text below and return them as JSON: "
            "invoice_number, vendor_name, client_name, invoice_date, due_date, "
            "line_items (list of objects with description, quantity, unit_price_usd, total_usd), total_amount_usd.\n\n"
            '"Invoice #INV-2048. From: Pixel Studio LLC. To: Horizon Marketing Group. Invoice '
            "Date: November 1, 2024. Due Date: November 30, 2024. Line Items: Logo Design — 1 "
            "unit @ $800.00 = $800.00; Social Media Graphics Pack — 3 units @ $150.00 = "
            '$450.00; Brand Guidelines Document — 1 unit @ $350.00 = $350.00. Total: $1,600.00."'
        ),
    },
    {
        "id": "P18",
        "task": "extract",
        "text": (
            "Extract the following fields from the research paper abstract below and return them as JSON: "
            "title, authors (list), year, journal, key_finding, methodology.\n\n"
            '"\'Attention Is All You Need\' by Ashish Vaswani, Noam Shazeer, Niki Parmar, '
            "Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin, "
            "published in 2017 in Advances in Neural Information Processing Systems. The paper "
            "introduces the Transformer architecture, which relies entirely on attention "
            "mechanisms, dispensing with recurrence and convolutions. The authors demonstrated "
            "state-of-the-art results on machine translation tasks while being significantly "
            'more parallelizable and faster to train than prior architectures."'
        ),
    },
    {
        "id": "P19",
        "task": "extract",
        "text": (
            "Extract the following fields from the flight itinerary below and return them as JSON: "
            "passenger_name, flights (list of objects with flight_number, departure_city, "
            "arrival_city, departure_datetime, arrival_datetime, seat), total_price_usd.\n\n"
            '"Passenger: Sarah J. Thompson. Flight 1: AA 204, departing New York (JFK) on '
            "Dec 5, 2024 at 08:15, arriving London (LHR) at 20:40, Seat 22A. Flight 2: AA 205, "
            "departing London (LHR) on Dec 12, 2024 at 11:00, arriving New York (JFK) at 14:25, "
            'Seat 18C. Total fare paid: $1,240.00."'
        ),
    },
    {
        "id": "P20",
        "task": "extract",
        "text": (
            "Extract the following fields from the restaurant review below and return them as JSON: "
            "restaurant_name, cuisine_type, location, overall_rating (out of 5), food_rating (out of 5), "
            "service_rating (out of 5), price_per_person_usd, highlights (list), drawbacks (list).\n\n"
            '"Visited Saffron House, a Persian restaurant in the Mission District of San '
            "Francisco. Overall I'd give it 4.5 out of 5. The food was a 5 — the lamb koresh "
            "was extraordinary and the saffron rice was perfectly fragrant. Service gets a 4, "
            "attentive but slightly slow on a busy Friday. Expect to spend around $55 per person. "
            "Highlights: amazing bread, wonderful wine selection, cozy atmosphere. Drawbacks: "
            'limited parking nearby, reservations hard to get on weekends."'
        ),
    },
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def slugify(model_name: str) -> str:
    """Turn a HuggingFace model path into a safe filename fragment."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", model_name)


def call_model(client: OpenAI, model: str, prompt: str) -> tuple[str, float, int, int]:
    """
    Returns (response_text, elapsed_seconds, prompt_tokens, completion_tokens).
    Raises on API errors so the caller can log them.
    """
    start = time.perf_counter()
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=512,
    )
    elapsed = time.perf_counter() - start

    response_text = completion.choices[0].message.content or ""
    prompt_tokens = completion.usage.prompt_tokens if completion.usage else 0
    completion_tokens = completion.usage.completion_tokens if completion.usage else 0

    return response_text, elapsed, prompt_tokens, completion_tokens


def tokens_per_second(completion_tokens: int, elapsed: float) -> float:
    if elapsed <= 0:
        return 0.0
    return round(completion_tokens / elapsed, 2)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def run_benchmark(prompt_ids: list[str] | None = None, dry_run: bool = False) -> Path:
    client = OpenAI(base_url=VLLM_BASE_URL, api_key=VLLM_API_KEY)

    selected = PROMPTS
    if prompt_ids:
        selected = [p for p in PROMPTS if p["id"] in prompt_ids]
        if not selected:
            print(f"No prompts matched IDs: {prompt_ids}", file=sys.stderr)
            sys.exit(1)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    model_slug = slugify(CURRENT_MODEL)
    output_path = RESULTS_DIR / f"{model_slug}_{timestamp}.csv"

    fieldnames = [
        "prompt_id",
        "task",
        "model",
        "prompt_tokens",
        "completion_tokens",
        "elapsed_seconds",
        "tokens_per_second",
        "response",
        "error",
        # manual scoring columns — fill these in after reviewing results
        "quality_score",  # 1=poor 2=ok 3=good
        "quality_notes",
    ]

    print(f"Model  : {CURRENT_MODEL}")
    print(f"Server : {VLLM_BASE_URL}")
    print(f"Prompts: {len(selected)}")
    print(f"Output : {output_path}")
    print()

    if dry_run:
        for p in selected:
            print(f"[{p['id']}] ({p['task']})\n{p['text'][:120]}...\n")
        return output_path

    with output_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()

        for prompt in tqdm(selected, desc="Running prompts"):
            row: dict = {
                "prompt_id": prompt["id"],
                "task": prompt["task"],
                "model": CURRENT_MODEL,
                "prompt_tokens": "",
                "completion_tokens": "",
                "elapsed_seconds": "",
                "tokens_per_second": "",
                "response": "",
                "error": "",
                "quality_score": "",
                "quality_notes": "",
            }

            try:
                response, elapsed, ptok, ctok = call_model(
                    client, CURRENT_MODEL, prompt["text"]
                )
                row["prompt_tokens"] = ptok
                row["completion_tokens"] = ctok
                row["elapsed_seconds"] = round(elapsed, 3)
                row["tokens_per_second"] = tokens_per_second(ctok, elapsed)
                row["response"] = response.replace("\n", " ↵ ")
            except Exception as exc:
                row["error"] = str(exc)
                tqdm.write(f"  ERROR [{prompt['id']}]: {exc}")

            writer.writerow(row)
            fh.flush()

    print(f"\nDone. Results saved to: {output_path}")
    return output_path


def print_summary(csv_path: Path) -> None:
    """Print a quick speed summary from a completed CSV."""
    import pandas as pd

    df = pd.read_csv(csv_path)
    df = df[df["error"].isna() | (df["error"] == "")]

    if df.empty:
        print("No successful rows to summarise.")
        return

    df["tokens_per_second"] = pd.to_numeric(df["tokens_per_second"], errors="coerce")
    df["elapsed_seconds"] = pd.to_numeric(df["elapsed_seconds"], errors="coerce")

    print("\n── Speed Summary ─────────────────────────────────────")
    by_task = (
        df.groupby("task")
        .agg(
            prompts=("prompt_id", "count"),
            avg_tok_s=("tokens_per_second", "mean"),
            avg_elapsed=("elapsed_seconds", "mean"),
        )
        .round(2)
    )
    print(by_task.to_string())

    overall_toks = df["tokens_per_second"].mean()
    print(f"\nOverall avg tokens/s : {overall_toks:.2f}")
    print("──────────────────────────────────────────────────────")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LLM benchmark runner")
    parser.add_argument(
        "--prompt-ids",
        nargs="+",
        metavar="ID",
        help="Run only these prompt IDs (e.g. P01 P02 P11)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print prompts without calling the API",
    )
    parser.add_argument(
        "--summary",
        metavar="CSV_PATH",
        help="Print speed summary for an existing results CSV and exit",
    )
    args = parser.parse_args()

    if args.summary:
        print_summary(Path(args.summary))
        sys.exit(0)

    csv_path = run_benchmark(prompt_ids=args.prompt_ids, dry_run=args.dry_run)

    if not args.dry_run:
        print_summary(csv_path)
