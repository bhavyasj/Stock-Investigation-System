"""Synthetic training data for the query-intent classifier (router of the retrieval engine)."""

import os
import json
import random

random.seed(11)
HERE = os.path.dirname(os.path.abspath(__file__))

companies = ["NVIDIA", "Intel", "Micron", "Nvidia", "INTC", "NVDA", "MU", "AMD", "Qualcomm", "Texas Instruments"]
metrics = ["revenue", "net income", "operating income", "gross margin", "R&D spending", "gross profit", "EPS",
           "diluted earnings per share", "cash and cash equivalents", "inventory", "operating expenses", "free cash flow",
           "data center revenue", "gaming revenue", "total assets", "capital expenditures"]
periods = ["Q1 fiscal 2025", "the second quarter of 2024", "fiscal 2023", "FY2026", "Q3 2025", "the fourth quarter of fiscal 2024",
           "2022", "fiscal year 2025", "the first quarter of 2026", "Q2 FY2027", "last quarter", "the latest fiscal year"]
years = ["2022", "2023", "2024", "2025", "2026"]
topics = ["export controls", "supply constraints", "AI demand", "inventory write-downs", "customer concentration", "restructuring",
          "foundry strategy", "HBM demand", "China restrictions", "pricing pressure", "competition", "the CHIPS Act",
          "product transitions", "cybersecurity", "litigation", "manufacturing delays"]
partners = ["TSMC", "Samsung", "Microsoft", "Apollo", "ASML", "SK hynix", "Meta", "Oracle", "Dell", "Brookfield"]
people = ["the CEO", "the CFO", "a director", "Jensen Huang", "Sanjay Mehrotra", "the chief technology officer", "executives", "insiders"]
relations = ["supplier", "customer", "partner", "competitor", "foundry partner", "largest customer"]

T = {
    "exact": [
        "what was {c}'s {m} in {p}", "{c} {m} {p}?", "tell me the {m} {c} reported for {p}",
        "give me the exact {m} figure for {c} in {p}", "how much {m} did {c} have in {p}",
        "what number did {c} report for {m} in {p}?", "{m} of {c} for {p}, please",
        "report the {m} that {c} disclosed for {p}", "find {c}'s reported {m} for {p}",
        "how many employees does {c} have", "what is the headcount of {c} at the end of {y}",
        "what was the dividend per share declared by {c} in {p}", "what does the term '{t}' refer to in {c}'s 10-K",
        "where does {c} mention {t}", "what amount of {m} was recorded by {c} for {p}",
    ],
    "semantic": [
        "why did {c}'s {m} change in {p}", "explain what management said about {t}", "how does {c} describe the impact of {t}",
        "what reasons does {c} give for its results in {p}", "what is {c}'s view on {t}", "summarise {c}'s discussion of {t}",
        "what are the main risks {c} sees around {t}", "how is {t} affecting {c}'s business", "what does {c} say drove growth in {y}",
        "describe {c}'s strategy regarding {t}", "what explanation does management offer for the decline in {m}",
        "in plain words, what does {c} say about {t}?", "what factors hurt {c}'s margins", "how worried is {c} about {t}",
        "what is the significance of {t} for {c}",
    ],
    "temporal": [
        "how has {c}'s {m} evolved since {y}", "show the trend of {c} {m} over the last {n} quarters",
        "compare {c}'s {m} between {y} and {y2}", "did {c}'s {m} go up or down from {p} to {p2}",
        "what was the year-over-year change in {c}'s {m} in {p}", "track {c}'s {m} quarter by quarter in {y}",
        "has {c}'s {m} grown every year since {y}", "what happened to {c}'s {m} after {y}",
        "{c} {m} growth rate from {y} to {y2}", "in which quarter of {y} was {c}'s {m} the highest",
        "how did {m} at {c} develop during fiscal {y}", "percentage change of {c}'s {m} from {y} to {y2}",
        "was {c}'s {m} higher in {p} than in {p2}", "timeline of {c}'s {m} since {y}",
    ],
    "relationship": [
        "who supplies {c}", "which companies are {c}'s main {r}s", "is {e} a {r} of {c}",
        "what is the relationship between {c} and {e}", "which insiders of {c} sold stock in {y}",
        "did {pp} sell {c} shares in {p}", "who are the largest customers of {c}", "list {c}'s partners mentioned in filings",
        "which firms compete with {c}", "how many shares did {pp} of {c} sell", "who owns more than 10% of {c}",
        "which executives at {c} traded shares recently", "what agreements does {c} have with {e}", "who manufactures chips for {c}",
        "which company did {c} acquire in {y}", "was the stock sale by {pp} under a 10b5-1 plan",
    ],
    "multi_step": [
        "did {c} hit its revenue guidance for {p}", "compare {c} and {c2} {m} growth in {y}",
        "{c} guided {m} for {p} - what was the actual number and did they beat it",
        "which grew faster in {y}, {c} or {c2}", "what is {c}'s {m} in the fourth quarter derived from the annual and quarterly figures",
        "did insiders sell {c} stock before the guidance cut in {p}", "rank {c}, {c2} and {c3} by {m} in {y}",
        "how does {c}'s actual {m} compare with what it forecast a quarter earlier",
        "first find {c}'s outlook for {p}, then check if results matched", "combine {c}'s quarterly reports to get full-year {m} for {y}",
        "was {c}'s {m} above or below the forecast range it gave", "what share of the combined revenue of {c} and {c2} did {c} have in {y}",
        "compare the outlook {c} gave with what {c} actually reported",
    ],
    "contradiction": [
        "{c} reported two different values for {m} in {p} - which is correct", "do {c}'s filings contradict each other on {m}",
        "is there a conflict between {c}'s press release and its 10-Q on {m}", "why does {c}'s {m} for {p} differ between documents",
        "{c} says {m} rose but another filing says it fell - is that inconsistent", "are {c}'s GAAP and non-GAAP numbers contradictory",
        "check whether {c}'s statements about {t} are consistent across filings", "was {c}'s {m} for {p} restated",
        "the 10-K and the earnings release give different {m} for {c} - explain", "is {c}'s fiscal {y} the same period as {c2}'s fiscal {y}",
        "find inconsistencies in what {c} reported about {t}", "does the {m} in {p} conflict with the figure reported a year later",
        "two sources disagree on {c}'s {m}; is this a real contradiction",
    ],
}


def fill(template):
    c, c2, c3 = random.sample(companies, 3)
    y = random.choice(years[:-1])
    y2 = str(int(y) + random.randint(1, 2))
    p, p2 = random.sample(periods, 2)
    q = template.format(c=c, c2=c2, c3=c3, m=random.choice(metrics), p=p, p2=p2, y=y, y2=y2,
                        t=random.choice(topics), e=random.choice(partners), pp=random.choice(people),
                        r=random.choice(relations), n=random.choice([4, 6, 8]))
    # light noise: casing and question marks vary in real questions
    if random.random() < 0.5:
        q = q[0].upper() + q[1:]
    if not q.endswith("?") and random.random() < 0.6:
        q += "?"
    return q


data = []
for intent, templates in T.items():
    seen = set()
    while len(seen) < 160:
        seen.add(fill(random.choice(templates)))
    data += [{"query": q, "intent": intent} for q in sorted(seen)]

test_queries = {q["query"].lower() for q in json.load(open(os.path.join(HERE, "test_queries.json")))}
assert not any(d["query"].lower() in test_queries for d in data), "training data overlaps test queries"
random.shuffle(data)
json.dump(data, open(os.path.join(HERE, "intent_train.json"), "w"), indent=1)
print(len(data), "training queries;", {k: sum(1 for d in data if d["intent"] == k) for k in T})
