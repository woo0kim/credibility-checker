# Credibility Checker

A website that checks whether a machine learning paper backs up its own claims. Paste an arXiv link or upload a PDF, then click a finding to see the claim, the evidence and the question still open.

## How a check works

1. Code reads the PDF, searches it for settings and headline numbers, opens the links to its code, and looks up its publication record.
2. A cheap model reads the paper once, along with those results. Code throws out any finding whose quoted source doesn't support it.
3. A stronger model looks again only when a claim seems to fail, and only at the passages involved. Unless it agrees, the finding is dropped. A retraction on the paper's own record needs no second look.
4. Code decides the result and the score. The site explains both under "How it works".

What keeps it cheap: one full read per paper, the strong model only for accusations, one shared report per arXiv paper for 30 days, a daily spending cap, and one small server with SQLite.

## Run it

Python 3.11.

```bash
python3.11 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
cp .env.example .env        # add ANTHROPIC_API_KEY, or set OFFLINE_DEMO=1 to look around without one
.venv/bin/uvicorn --factory credcheck.web.app:create_app --reload
```

## Test it

```bash
.venv/bin/python -m pytest                    # free, no network
.venv/bin/python -m tools.fetch_real_papers   # once, the real papers used by the evaluation
.venv/bin/python -m eval.run_eval --trials 3  # calls the models and costs money
```

The evaluation has 30 cases, including honest papers that look suspicious. Run it before changing a model or a prompt. Falsely accusing a paper is the worst error, then clearing a bad one.

**Status:** the checks haven't been evaluated with a real model yet. Do that before opening the site to the public.

## Put it online

You need a server with Docker (2 GB of memory is a sensible start) and a domain pointing to it.

```bash
cp .env.example .env        # fill in the keys and CONTACT_EMAIL
DOMAIN=example.org docker compose up -d --build
```

Run one copy only, because the queue lives inside it. Everything is stored in the `data` volume, so back that up.

```bash
DOMAIN=example.org docker compose exec app python -m credcheck.admin stats        # checks and spending
DOMAIN=example.org docker compose exec app python -m credcheck.admin corrections  # mistakes people reported
DOMAIN=example.org docker compose exec app python -m credcheck.admin hide 2501.00001
```

The privacy and terms pages are drafts. Have someone qualified read them, above all before setting `AUTHOR_PAGES=1`, which shows a middle score per author once three of their papers are scored.

## Where things are

- `credcheck/engine`: reading papers, outside checks, model calls, verdict and score
- `credcheck/web`: pages, queue, limits and storage
- `eval`: evaluation cases and grader

Raise `ENGINE_VERSION` in `credcheck/web/worker.py` when a change should replace older reports.
