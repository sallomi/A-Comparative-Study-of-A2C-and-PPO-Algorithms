# A2C with TensorFlow/Keras for POI itinerary planning

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, optimizers, Model
from datetime import datetime, timedelta
from PoiEnv import poi_env
from utils import neural_poi_map
from utils import get_weather

class Actor(Model):
    def __init__(self, input_dim, output_dim):
        super(Actor, self).__init__()
        self.fc1 = layers.Dense(64, activation='relu', input_shape=(input_dim,))
        self.fc2 = layers.Dense(output_dim, activation='softmax')

    def call(self, x):
        x = self.fc1(x)
        return self.fc2(x)

class Critic(Model):
    def __init__(self, input_dim):
        super(Critic, self).__init__()
        self.fc1 = layers.Dense(64, activation='relu', input_shape=(input_dim,))
        self.fc2 = layers.Dense(1)

    def call(self, x):
        x = self.fc1(x)
        return self.fc2(x)

def train_a2c(env, actor, critic, optimizer_actor, optimizer_critic, poi_start, time_input, date_input,temp=None, rain=None, episodes=50, gamma=0.99):
    map_p2a, map_a2p = neural_poi_map()
    best_path, best_reward = [], -1e9
    # Prepare a tiny weather tensor once
    if temp is None:
        rain_flag = 0.0
        weather_vec = None
    else:
        rain_flag = 1.0 if (rain == "rain") else 0.0
        weather_vec = tf.convert_to_tensor([temp, rain_flag], dtype=tf.float32)  # [2]

    for _ in range(episodes):
        state: np.ndarray = env.reset(poi_start, timedelta(hours=time_input), date_input)
        done = False
        states, actions, rewards = [], [], []
       
        while not done:
            # Build augmented state = [env_state, temp, rain_flag]
            state_t = tf.convert_to_tensor(state, dtype=tf.float32) 
            if weather_vec is not None:
                state_t = tf.concat([state_t, weather_vec], axis=0)
            state_t_b = tf.expand_dims(state_t, axis=0)   
            
            probs = tf.squeeze(actor(state_t_b), axis=0) 
            
            # Vectorized mask
            
            valid_indices = [map_p2a[poi] for poi in env.action_space if poi in map_p2a]
            mask = tf.scatter_nd(indices=tf.reshape(tf.constant(valid_indices, dtype=tf.int32), [-1, 1]),
                     updates=tf.ones([len(valid_indices)], dtype=tf.float32),
                     shape=tf.shape(probs))
            
            masked = probs * mask
            total = tf.reduce_sum(masked)
            if total <= 0:
                break
            probs = masked / (total + 1e-8)
            a_idx = tf.cast(tf.random.categorical(tf.math.log(probs[None, :]), 1)[0, 0], tf.int32)
            action = map_a2p[int(a_idx.numpy())]
            if action not in env.action_space:
                continue

            new_state, r, done = env.step(action)
            
            # Store 1-D tensors for cleaner stacking later
            states.append(state_t)              # keep as tensors
            actions.append(a_idx)         # keep as tensor ints
            rewards.append(tf.cast(r, tf.float32))
            
            state = new_state
        if not rewards:
            continue
        # Compute returns (Qvals) backwards
        Qvals = []
        G = tf.constant(0.0, dtype=tf.float32)
        for r in reversed(rewards):
            G = r + gamma * G
            Qvals.insert(0, G)
        Qvals = tf.stack(Qvals)
        # Stack states, actions
        states_t = tf.stack(states, axis=0)
        actions_t = tf.cast(tf.stack(actions), tf.int32)
    
        with tf.GradientTape() as tape_c:
            V = tf.squeeze(critic(states_t), axis=1)           # [T]
            critic_loss = tf.reduce_mean(tf.square(Qvals - V)) # MSE(V, return)
        grads_c = tape_c.gradient(critic_loss, critic.trainable_variables)
        grads_c = [tf.clip_by_norm(g, 0.5) if g is not None else None for g in grads_c]
        optimizer_critic.apply_gradients(zip(grads_c, critic.trainable_variables))
        # Advantage (stop-grad so actor doesn’t update critic)
        advantage = tf.stop_gradient(Qvals - V)
        with tf.GradientTape() as tape_a:
            pi = actor(states_t)                                # probs [T, n_actions]
            action_logp = tf.math.log(tf.gather(pi, actions_t, batch_dims=1) + 1e-8)
            entropy = -tf.reduce_mean(tf.reduce_sum(pi * tf.math.log(pi + 1e-8), axis=1))
            actor_loss = -tf.reduce_mean(action_logp * advantage) - 0.01 * entropy  # 0.01 is typical
        grads_a = tape_a.gradient(actor_loss, actor.trainable_variables)
        grads_a = [tf.clip_by_norm(g, 0.5) if g is not None else None for g in grads_a]

        optimizer_actor.apply_gradients(zip(grads_a, actor.trainable_variables))
        
        ep_reward = float(tf.reduce_sum(tf.stack(rewards)))
        if ep_reward > best_reward:
            best_reward = ep_reward
            # reconstruct best_path from recorded actions
            best_path = [map_a2p[int(a.numpy())] for a in actions]

    return best_path, best_reward

def evaluate_a2c(df_poi_it, df_crowding, df_poi_time_travel, df_weather, group_data,popular_top3_ids=None):
    # 1) Build env + models
    env = poi_env(df_poi_it, df_crowding, df_poi_time_travel)
    BASE_STATE = len(env.poi_set) + 2        # [current_poi, elapsed] + one-hots
    WEATHER_DIM = 2                          # [temp, rain_flag]

    input_dim = BASE_STATE + WEATHER_DIM     # == len(df_poi_it.id)+4 in your case
    output_dim = len(env.poi_set)
    actor = Actor(input_dim, output_dim)
    critic = Critic(input_dim)
    optimizer_actor = optimizers.Adam(learning_rate=1e-3)
    optimizer_critic = optimizers.Adam(learning_rate=1e-3)

    poi_start = group_data['poi'].iloc[0]
    date_input = datetime.strptime(group_data['data_visita'].iloc[0], '%Y-%m-%d')
    
    # Weather
    temp, rain = get_weather(date_input, df_weather)
    first_visit_time = datetime.strptime(group_data['ora_visita'].iloc[0], '%H:%M:%S')
    last_visit_time = datetime.strptime(group_data['ora_visita'].iloc[-1], '%H:%M:%S')
    last_poi = group_data['poi'].iloc[-1]
    mask = df_poi_it['id'].astype(str) == str(last_poi)
    last_poi_visit_mins = int(df_poi_it.loc[mask, 'Time_Visit'].iloc[0]) if mask.any() else 0
    hours = (last_visit_time + timedelta(minutes=last_poi_visit_mins)).hour - first_visit_time.hour
    time_input = int(max(0, hours))
    # 3) Train A2C and get best path/reward

    best_path, best_reward = train_a2c(env, actor, critic, optimizer_actor, optimizer_critic, poi_start, time_input, date_input,temp=temp, rain=rain, episodes=10)
    # 4) Recompute stats ON the best_path (fresh env + replay)
    env_eval = poi_env(df_poi_it, df_crowding, df_poi_time_travel)
    env_eval.reset(poi_start, timedelta(hours=time_input), date_input)
    for a in best_path:
        _ , _ , _ = env_eval.step(a)
    total_time_visit, total_time_distance, total_time_crowd, time_left = env_eval.time_stats()
    
    # 5) Popular POI visited — keep consistent with your global metric
    if popular_top3_ids is not None:
        popular_poi = list(popular_top3_ids)
    elif 'popularity' in df_poi_it.columns:  
        popular_poi = df_poi_it.sort_values('popularity', ascending=False)['id'].values[:3]
    else:
        # fallback (runs even without popularity table, but consider passing popular_top3_ids from main)
        popular_poi = df_poi_it.sort_values(by='Time_Visit', ascending=False)['id'].values[:3]
    popular_poi_visited = len(set(best_path) & set(popular_poi))  

    return {
        'itinerary': best_path,
        'reward': best_reward,
        'time_visit': total_time_visit,
        'time_distance': total_time_distance,
        'time_crowd': total_time_crowd,
        'time_left': time_left,
        'popular_poi_visited': popular_poi_visited,
        'poi_len': len(best_path),
        'temp': temp,
        'rain': rain
    }
