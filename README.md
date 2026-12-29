# Airforce API

A FastAPI service over trained random forests. Pick two of 14 countries and it estimates how a hypothetical air conflict between them would end. It also labels 82 air systems as modern or traditional.

**Live site and dashboard: https://retrod18.github.io/airforce/**

[![Airforce API website](docs/hero.jpg)](https://retrod18.github.io/airforce/)

## Run locally

```sh
git clone https://github.com/Retrod18/airforce.git
cd airforce
pip install -r requirements.txt
uvicorn src.main:app --reload
```

Open `http://localhost:8000/docs` to try every endpoint.

| Endpoint | Returns |
| --- | --- |
| `GET /api/countries` | Country profiles, with an optional risk zone filter |
| `GET /api/systems` | Air systems, filterable |
| `GET /api/compare` | Two countries side by side |
| `POST /api/predict/classify-system` | Modern or traditional, with confidence |
| `GET /api/predict/war` | Outcome chances and win score for two countries |

## Models

| Model | Type | Recorded test score |
| --- | --- | --- |
| System classifier | Random forest, 200 trees | 95% accuracy |
| Conflict outcome | Random forest, 300 trees | 71% accuracy |
| Win score | Random forest, 200 trees | R² 0.71 |

The conflict models learned from 700 hypothetical scenarios, so they show machine learning at work and say nothing about real conflicts.

## Website

`docs/` is a static site. The two conflict forests are exported tree by tree and run in the browser, and match the Python models on all 182 country pairs.
