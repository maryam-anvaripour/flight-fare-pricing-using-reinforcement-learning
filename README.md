In this study, we developed reinforcement learning environments to explore dynamic 
pricing strategies in the airline industry. In the first environment an airline adjusts ticket 
prices without competitors, and in another one, rival airlines simultaneously update 
fares and compete for customer demand. These environments were modeled in 
Gymnasium and integrated with Stable-Baselines3 to train agents using PPO and 
Advantage Actor-Critic (A2C). Experimental results show that in the first environment 
PPO achieved higher profits while maintaining near-complete seat sales, whereas in 
the competitive environment A2C performed slightly better in terms of profitability 
despite similar seat utilization.  
