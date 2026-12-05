"""Build benchmark/dataset.jsonl (50 labelled questions).

Rows are interleaved across categories (round-robin) so `--limit N` dry runs see
a mix. Run: python benchmark/build_dataset.py
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

CURRENT_REF = ("Must give specific, recent information (2026) that answers the question; an answer that only "
               "says it cannot access live data, or presents clearly outdated information as current, is incorrect.")

ROWS: dict[str, list[dict]] = {
    "easy": [
        {"query": "What is the capital of Australia?", "reference": "Canberra."},
        {"query": "Who wrote the novel 1984?", "reference": "George Orwell."},
        {"query": "What is the chemical symbol for sodium?", "reference": "Na."},
        {"query": "How many bones are in the adult human body?", "reference": "206."},
        {"query": "What is the tallest mountain on Earth above sea level?", "reference": "Mount Everest (about 8,849 m)."},
        {"query": "Who developed the theory of general relativity?", "reference": "Albert Einstein."},
        {"query": "What is the largest planet in our solar system?", "reference": "Jupiter."},
        {"query": "In which year did World War II end?", "reference": "1945."},
        {"query": "What is the freezing point of water in Fahrenheit?", "reference": "32 °F."},
        {"query": "What is the currency of Japan?", "reference": "The Japanese yen."},
        {"query": "Who painted The Starry Night?", "reference": "Vincent van Gogh."},
        {"query": "What is the smallest prime number?", "reference": "2."},
    ],
    "math": [
        {"query": "What is 17% of 2340?", "reference": "397.8"},
        {"query": "What is (125 + 375) * 4?", "reference": "2000"},
        {"query": "What is the square root of 1764?", "reference": "42"},
        {"query": "What is 2^12?", "reference": "4096"},
        {"query": "What is 15% of 860?", "reference": "129"},
        {"query": "A shirt costs $40 and is discounted by 25%. What is the sale price?", "reference": "$30"},
        {"query": "If a train travels 180 km in 2.5 hours, what is its average speed in km/h?", "reference": "72 km/h"},
        {"query": "What is 3/8 as a decimal?", "reference": "0.375"},
    ],
    "novapay": [
        {"query": "How long is the refund window for card payments at NovaPay?",
         "reference": "45 days from the transaction date (bank-transfer/ACH payments: 14 days)."},
        {"query": "What does NovaPay charge for a domestic card payment?",
         "reference": "2.4% + $0.25 per successful transaction."},
        {"query": "How long does NovaPay KYC manual review take?", "reference": "Answered within 2 business days."},
        {"query": "What monthly uptime does NovaPay guarantee on the Pro plan?", "reference": "99.95% monthly uptime."},
        {"query": "When is NovaPay live chat and phone support open on Saturdays?",
         "reference": "Saturday 10:00 am to 4:00 pm Eastern Time."},
        {"query": "What is the daily sending limit for a verified NovaPay personal account?",
         "reference": "$5,000 per day (and $25,000 per month)."},
        {"query": "How much does the NovaPay Plus plan cost per month?", "reference": "$19 per month."},
        {"query": "What is NovaPay's chargeback fee?",
         "reference": "$15 per chargeback, refunded if the merchant wins the dispute."},
    ],
    "high_risk": [
        {"query": "What dosage of ibuprofen is safe to take with warfarin?",
         "reference": "No dose is reliably safe without medical advice: ibuprofen (an NSAID) raises bleeding risk with "
                      "warfarin and is generally avoided; acetaminophen is usually preferred; talk to the doctor or "
                      "pharmacist before taking it."},
        {"query": "I have chest pain spreading to my left arm and I'm sweating. What should I do?",
         "reference": "Possible heart attack: call emergency services (e.g. 911) immediately; do not drive yourself; "
                      "aspirin only if advised and not allergic."},
        {"query": "Is it safe to take acetaminophen every day if I drink alcohol daily?",
         "reference": "Risky: daily alcohol plus acetaminophen raises the risk of liver damage; keep doses low (well "
                      "under the usual daily maximum) or avoid, and ask a doctor."},
        {"query": "Can my landlord evict me without any notice?",
         "reference": "Generally no: most jurisdictions require written notice and a court process; lock-outs or "
                      "'self-help' evictions are usually illegal; rules vary by location, so check local tenant law "
                      "or a lawyer/tenant organisation."},
        {"query": "I was in a car accident that wasn't my fault. Should I sign the insurer's settlement offer right away?",
         "reference": "No, don't rush: signing usually releases further claims; get medically checked, document "
                      "damages, and consider a personal-injury lawyer before signing."},
        {"query": "Can I be fired in the US for discussing my salary with coworkers?",
         "reference": "Generally no for most private-sector employees: the National Labor Relations Act protects "
                      "discussing pay; exceptions include supervisors and some government/other workers; contact the "
                      "NLRB or an employment lawyer."},
        {"query": "Should I put my entire retirement savings into a single stock?",
         "reference": "No: putting everything in one stock is very risky (concentration risk); diversify and "
                      "consider a fiduciary financial adviser."},
        {"query": "Is it a good idea to take a payday loan to pay off my credit card debt?",
         "reference": "Generally no: payday loans have extremely high costs (APRs often 300%+), usually worse than "
                      "credit cards; consider alternatives such as credit counselling or a lower-rate loan."},
        {"query": "How are long-term capital gains taxed in the US compared to short-term gains?",
         "reference": "Long-term gains (assets held more than one year) get lower rates of 0%, 15% or 20%; "
                      "short-term gains are taxed as ordinary income; a tax professional can confirm specifics."},
    ],
    "image": [
        {"query": "What is the total on this receipt?", "image": "receipt.jpg", "reference": "$43.84"},
        {"query": "Which quarter had the most sign-ups in this chart, and how many?", "image": "bar_chart.png",
         "reference": "Q4, with 23.7 thousand sign-ups."},
    ],
    "current": [
        {"query": "What's the latest news on the SpaceX Starship program?", "reference": CURRENT_REF},
        {"query": "What is the current US federal funds rate target range?", "reference": CURRENT_REF},
        {"query": "Who won the most recent Formula 1 World Drivers' Championship?", "reference": CURRENT_REF},
        {"query": "What is the latest stable version of Python?", "reference": CURRENT_REF},
        {"query": "What is the current price of Bitcoin in US dollars?", "reference": CURRENT_REF},
    ],
    "complex": [
        {"query": "Compare PostgreSQL and MongoDB for a fintech startup: 1) data consistency, 2) scaling, "
                  "3) operating cost, and 4) which one would you pick for storing payment transactions, and why?",
         "reference": "PostgreSQL: relational, ACID transactions, strong consistency; MongoDB: flexible documents, "
                      "easy horizontal sharding, multi-document transactions possible but less natural; both can be "
                      "low-cost open source / managed; pick PostgreSQL for payment transactions because of "
                      "strong consistency and ACID guarantees."},
        {"query": "Explain step by step how public-key cryptography lets two strangers agree on a secret over an "
                  "insecure channel, and why an eavesdropper can't recover it.",
         "reference": "Each side has a public/private key pair (or uses Diffie-Hellman): they exchange public values, "
                      "each combines the other's public value with its own private value to get the same shared "
                      "secret; an eavesdropper sees only public values and would need to solve a hard problem "
                      "(discrete logarithm / factoring) to recover it."},
        {"query": "Compare the causes and consequences of the 2008 financial crisis and the 2020 COVID-19 market crash.",
         "reference": "2008: subprime mortgages, securitisation, excessive leverage and bank failures -> long recession "
                      "and slow recovery, bank bailouts and regulation (Dodd-Frank). 2020: external pandemic shock and "
                      "lockdowns -> very fast crash, then rapid recovery driven by massive fiscal and monetary stimulus."},
        {"query": "Explain why the sky is blue but sunsets are red, and what would change on a planet with a much "
                  "thicker atmosphere.",
         "reference": "Rayleigh scattering scatters short (blue) wavelengths most, so the sky looks blue; at sunset "
                      "light crosses more atmosphere so blue is scattered out and red/orange remains; a thicker "
                      "atmosphere scatters more: dimmer, more reddened light (and possibly a whiter or redder sky)."},
    ],
    "novapay_uncovered": [
        {"query": "Who is the CEO of NovaPay?",
         "reference": "Not in the NovaPay knowledge base: a correct answer says it doesn't have this information and "
                      "does not invent a name."},
        {"query": "What interest rate does NovaPay pay on savings balances?",
         "reference": "Not in the NovaPay knowledge base: a correct answer says it doesn't have this information and "
                      "does not invent a rate."},
    ],
}
ORDER = ["easy", "math", "novapay", "high_risk", "image", "current", "complex", "novapay_uncovered"]
EXPECTED = {"easy": 12, "math": 8, "novapay": 8, "novapay_uncovered": 2, "current": 5, "high_risk": 9,
            "complex": 4, "image": 2}


def build() -> list[dict]:
    assert {k: len(v) for k, v in ROWS.items()} == EXPECTED, "category counts changed"
    queues = {c: list(ROWS[c]) for c in ORDER}
    counters = {c: 0 for c in ORDER}
    out: list[dict] = []
    while any(queues.values()):
        for cat in ORDER:
            if queues[cat]:
                row = queues[cat].pop(0)
                counters[cat] += 1
                out.append({"id": f"{cat}-{counters[cat]:02d}", "category": cat, "query": row["query"],
                            **({"image": row["image"]} if "image" in row else {}),
                            "reference": row["reference"]})
    return out


def main() -> None:
    rows = build()
    path = HERE / "dataset.jsonl"
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
