# Flight Fare Pricing with Reinforcement Learning

Custom [Gymnasium](https://gymnasium.farama.org/) environments for dynamic airline ticket pricing, designed from an exploratory analysis of a large flight-price dataset. Two settings are covered, **without competition** (a monopoly) and **with competing airlines**, and PPO and A2C agents from [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) are trained and compared on both.

> **Status:** research / proof of concept. The environments are simplified simulations, and the differences between PPO and A2C are small. See [Limitations](#limitations).

## Table of Contents

- [Overview](#overview)
- [Data and Exploratory Analysis](#data-and-exploratory-analysis)
- [The Environments](#the-environments)
- [Training and Evaluation](#training-and-evaluation)
- [Results](#results)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Limitations](#limitations)
- [Future Work](#future-work)

## Overview

Airline pricing is a dynamic revenue-management problem: fares for the same flight change with distance, stops, airline and competitor behavior, not just with seat availability or time to departure. This project:

1. **Analyzes** real fare data to understand what drives prices.
2. **Builds** a simulated pricing environment where an agent adjusts fares hourly over a 14-day horizon, first alone, then against rival airlines.
3. **Trains** PPO and A2C agents to maximize revenue and compares them.

Everything lives in a single notebook, `FlightFarePricingAgent.ipynb`. A longer write-up is in [`report/FlightFarePricingAgent.pdf`](report/FlightFarePricingAgent.pdf).

## Data and Exploratory Analysis

Two datasets are used:

- [**Flight Prices**](https://www.kaggle.com/datasets/dilwong/flightprices): each row is a purchasable ticket found on Expedia between 2022-04-16 and 2022-10-05, to and from 16 US airports (ATL, DFW, DEN, ORD, LAX, CLT, MIA, JFK, EWR, SFO, DTW, BOS, PHL, LGA, IAD, OAK). The file `itineraries.csv` has about **82 million rows**, so the notebook processes it with PySpark.
- [**A second Flight Prices dataset**](https://www.kaggle.com/datasets/anshuman0427/flight-price-dataset) with different airports and airlines, used (as `Data_Train.csv`) to compare airline pricing for the competition environment.

Key findings:

- **Prices are mostly stable** for a given flight across days. When they do change, they can change even when the number of remaining seats is constant, with no clear trend of getting more expensive near departure or as seats sell out. Pricing therefore depends on more than time and availability.
- **Distance and duration:** in non-stop flights, total fare rises with both travel duration and distance.
- **Stops:** itineraries with more stops are generally more expensive.
- **Airlines:** among non-stop flights, American Airlines and Alaska Airlines charge higher fares on average.
- **Routes:** there are about 6 million unique tickets (`legId`), but only about **4,700 distinct routes** (start airport, destination airport and sequence of operating airlines).

## The Environments

Both environments simulate a 14-day horizon (336 hourly steps) and are built with Gymnasium.

### `TicketPricingEnv`: no competition

| Component | Description |
|---|---|
| **Flights** | `num_flights` flights (default 15, 100 in training and testing), each with 150 seats and a random base fare drawn from U(100, 300). Departures are spread evenly between hour 24 and the end of the horizon. |
| **Observation** | Per flight: `[time to departure, seats remaining, current price]`, flattened into one vector. |
| **Action space** | `MultiDiscrete`: one choice per flight among price multipliers `[0.9, 0.95, 1.0, 1.05, 1.1]` (-10% to +10%). The multiplier is applied to the flight's base fare, and the price is clipped to [50, 1000]. |
| **Demand** | Poisson arrivals per flight and hour, with rate `max(0.1, 5 / (price / base price))`, so lower prices attract more customers. |
| **Reward** | Revenue from tickets sold in that step (tickets sold = min(demand, seats remaining)). |
| **Termination** | End of the 14-day horizon. |

### `TicketPricingEnvComp`: with competitors

| Component | Description |
|---|---|
| **Competitors** | 2 rival airlines per flight. Their starting prices are the base fare times U(0.8, 1.2), and each hour their prices follow a random walk (multiplied by U(0.95, 1.05), clipped to [50, 1000]). They do not react to the agent. |
| **Observation** | Per flight: `[time to departure, own seats remaining, own price, average competitor price]`. |
| **Action space** | Same as above: price multipliers per flight. |
| **Demand and choice** | Each flight-hour, total market demand is Poisson(10). Each customer picks one airline using a softmax over `-0.01 * price`, so cheaper airlines are favored. A sale reduces the chosen airline's seats, if any are left. |
| **Reward** | Revenue from the agent's own tickets only. |
| **Termination** | End of the 14-day horizon. |

## Training and Evaluation

- **Libraries:** Stable-Baselines3 with `MlpPolicy`, 4 parallel environments of 100 flights each, `seed=0`.
- **PPO:** learning rate 0.00001, 10 epochs, batch size 16, 10,000 timesteps.
- **A2C:** learning rate 0.00001, 15,000 timesteps.
- **Evaluation:** 20 episodes on a 100-flight environment with a stochastic policy (`deterministic=False`). The seats-sold rate is the share of all seats that were sold by departure.

## Results

| Environment | Model | Avg. seats sold rate | Min. seats sold rate | Avg. reward (revenue) |
|---|---|:---:|:---:|:---:|
| Without competition | **PPO** | 0.997 | 0.995 | **2,965,191** |
| Without competition | A2C | 0.996 | 0.993 | 2,957,535 |
| With competition | PPO | 0.978 | 0.970 | 2,893,927 |
| With competition | **A2C** | 0.977 | 0.971 | **2,903,563** |

- **Without competition:** both algorithms sell over 99% of the seats, and PPO earns slightly more revenue.
- **With competition:** seat utilization falls to about 98%, and the gap narrows. PPO sells marginally more seats, while A2C earns marginally more revenue.

The gaps between the two algorithms are small, about 0.3% of revenue in both settings. See [Limitations](#limitations) before drawing conclusions about which algorithm is better.

Evaluation uses a stochastic policy and unseeded environment resets, so numbers will vary slightly between runs.

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── FlightFarePricingAgent.ipynb   # EDA, environments, training and evaluation
├── data/                          # itineraries.csv and Data_Train.csv (see Usage)
├── assets/                        # figures used in this README
└── report/
    └── FlightFarePricingAgent.pdf
```

## Installation

You need **Java** (required by Spark) in addition to the Python packages:

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install pyspark findspark isodate pandas numpy matplotlib seaborn gymnasium stable-baselines3 jupyter
```

## Usage

1. Download both datasets and place `itineraries.csv` and `Data_Train.csv` where the notebook can read them. It uses relative paths, so put them next to the notebook or change the paths.
2. In the Spark setup cell, change `spark.local.dir` (currently `E:/spark-temp`) to a folder that exists on your machine with enough free disk space.
3. Start Jupyter and run the notebook in order:

   ```bash
   jupyter notebook FlightFarePricingAgent.ipynb
   ```

   The notebook covers EDA, the no-competition environment and its PPO/A2C training, then the competition EDA, the competitive environment and its training.

`itineraries.csv` is very large, so the Spark part needs a lot of disk space and time. To only run the environments and training, you can skip the EDA cells, since the environments don't depend on the data files.

## Limitations

- **Simplified, hand-set simulations.** The data motivated the design, but the environment parameters (base fares, demand rate, price sensitivity, competitor behavior) are not fitted to the datasets.
- **Demand is high relative to capacity** (about 5 expected buyers per flight-hour against 150 seats), so nearly all seats sell whatever the pricing policy. No random or fixed-price baseline is reported, so the gain from learning is not quantified.
- **Prices are multipliers of a fixed base fare**, not changes to the current price, and demand depends only on that multiplier.
- **Competitors follow a random walk** and do not react to the agent, so there is no strategic interaction.
- **Small differences, unequal budgets.** PPO was trained for 10,000 timesteps and A2C for 15,000, evaluation uses only 20 episodes, and the PPO/A2C gaps are about 0.3% of revenue, so the ranking in each setting is tentative.
- **Reproducibility:** the environments draw random numbers from NumPy's global generator, so the `seed` argument does not make them deterministic.

## Future Work

- Richer customer choice models.
- Additional market uncertainty such as cancellations and demand shocks.
- Other RL algorithms.
- Reactive (strategic) competitors, baselines for comparison, more seeds and equal training budgets.
