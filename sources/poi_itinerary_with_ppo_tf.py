# poi_itinerary_with_ppo_tf.py
import tensorflow as tf
from tensorflow.keras import layers, optimizers, Model
from datetime import datetime, timedelta
from utils import get_weather
from PoiEnv import poi_env
from utils import neural_poi_map

class PPOActor(Model):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.fc1 = layers.Dense(64, activation='relu', input_shape=(input_dim,))
        self.fc2 = layers.Dense(output_dim, activation='softmax')

    def call(self, x):
        
        return self.fc2(self.fc1(x))

class PPOCritic(Model):
    def __init__(self, input_dim):
        super().__init__()
        self.fc1 = layers.Dense(64, activation='relu', input_shape=(input_dim,))
        self.fc2 = layers.Dense(1)

    def call(self, x):
        
        return self.fc2(self.fc1(x))

def compute_gae(rewards, values, dones,gamma=0.99, lam=0.95):
    # rewards, values, dones: [T] tensors
    T = tf.shape(rewards)[0]
    adv = tf.TensorArray(tf.float32, size=T)
    gae = tf.constant(0.0, tf.float32)
    # Append bootstrap value 0
    values_ext = tf.concat([values, tf.zeros([1], dtype=tf.float32)], axis=0)
    
    for t in tf.range(T-1, -1, -1):
        delta = rewards[t] + gamma * values_ext[t+1] * (1.0 - dones[t]) - values_ext[t]
        gae = delta + gamma * lam * (1.0 - dones[t]) * gae
        adv = adv.write(t, gae)
    advantages = adv.stack()
    returns = advantages + values
    return advantages, returns
def rollout_episode(env, actor, critic, map_p2a, map_a2p, poi_start, time_input, date_input,
                    temp=None, rain=None, max_steps=300):
    # prepare weather vec
    weather_vec = None
    if temp is not None:
        rain_flag = 1.0 if (rain == "rain") else 0.0
        weather_vec = tf.convert_to_tensor([temp, rain_flag], tf.float32)

    state = env.reset(poi_start, timedelta(hours=time_input), date_input)
    done = False

    states, actions, log_probs, rewards, values, dones = [], [], [], [], [], []
    visited = []

    for _ in range(max_steps):
        s = tf.convert_to_tensor(state, tf.float32)
        if weather_vec is not None:
            s = tf.concat([s, weather_vec], axis=0)   # [D]
        sb = tf.expand_dims(s, 0)                     # [1, D]

        probs = tf.squeeze(actor(sb), axis=0)         # [A]
        # mask invalid actions
        mask = tf.convert_to_tensor(env.get_action_mask(), tf.float32)  # [A]
        masked = probs * mask
        total = tf.reduce_sum(masked)
        if total <= 0:
            break
        probs = masked / (total + 1e-8)

        a_idx = tf.cast(tf.random.categorical(tf.math.log(tf.expand_dims(probs, 0)), 1)[0, 0], tf.int32)
        action = map_a2p[int(a_idx.numpy())]
        if action not in env.action_space:
            continue

        v = tf.squeeze(critic(sb), axis=1)[0]         # scalar value
        new_state, r, d = env.step(action)

        states.append(s)                               # [D]
        actions.append(a_idx)                          # int32
        log_probs.append(tf.math.log(tf.gather(probs, a_idx) + 1e-8))  # scalar
        rewards.append(tf.cast(r, tf.float32))
        values.append(v)
        dones.append(tf.cast(d, tf.float32))
        visited.append(action)

        state = new_state
        if d: break

    if len(states) < 2:   # not enough data
        return None

    # Pack tensors
    states_t  = tf.stack(states, axis=0)              # [T, D]
    actions_t = tf.stack(actions, axis=0)             # [T]
    logp_old  = tf.stack(log_probs, axis=0)           # [T]
    rewards_t = tf.stack(rewards, axis=0)             # [T]
    values_t  = tf.stack(values, axis=0)              # [T]
    dones_t   = tf.stack(dones, axis=0)               # [T]

    return {
        "states": states_t, "actions": actions_t, "logp_old": logp_old,
        "rewards": rewards_t, "values": values_t, "dones": dones_t,
        "visited": visited
    }
    
def train_ppo(env, actor, critic, opt_actor, opt_critic, poi_start, time_input, date_input,
              temp=None, rain=None, episodes=50, gamma=0.99, lam=0.95,
              ppo_epochs=4, batch_size=32, clip_eps=0.2, entropy_coef=0.01):
    map_p2a, map_a2p = neural_poi_map()
    best_path, best_reward = [], -1e9

    for _ in range(episodes):
        traj = rollout_episode(env, actor, critic, map_p2a, map_a2p,
                               poi_start, time_input, date_input, temp, rain)
        if traj is None:
            continue

        states = traj["states"]
        actions = traj["actions"]
        logp_old = traj["logp_old"]
        rewards = traj["rewards"]
        values  = traj["values"]
        dones   = traj["dones"]
        visited = traj["visited"]

        # GAE + returns (tensors)
        advantages, returns = compute_gae(rewards, values, dones, gamma, lam)
        # normalize advantages (helps stability)
        advantages = (advantages - tf.reduce_mean(advantages)) / (tf.math.reduce_std(advantages) + 1e-8)

        T = tf.shape(states)[0]
        idxs = tf.range(T)
        idxs = tf.random.shuffle(idxs)

        # mini-batch PPO updates
        for _ in range(ppo_epochs):
            for start in tf.range(0, T, batch_size):
                end = tf.minimum(start + batch_size, T)
                mb_idx = idxs[start:end]
                mb_states = tf.gather(states, mb_idx)
                mb_actions = tf.cast(tf.gather(actions, mb_idx), tf.int32)
                mb_adv = tf.gather(advantages, mb_idx)
                mb_ret = tf.gather(returns, mb_idx)
                mb_logp_old = tf.gather(logp_old, mb_idx)

                with tf.GradientTape() as tape_a, tf.GradientTape() as tape_c:
                    pi = actor(mb_states)  # [B, A]
                    # select prob of taken action
                    pi_a = tf.gather(pi, mb_actions, axis=1, batch_dims=1)
                    new_logp = tf.math.log(pi_a + 1e-8)

                    ratio = tf.exp(new_logp - mb_logp_old)
                    clipped = tf.clip_by_value(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    policy_loss = -tf.reduce_mean(tf.minimum(ratio * mb_adv, clipped * mb_adv))

                    # entropy for exploration
                    entropy = -tf.reduce_mean(tf.reduce_sum(pi * tf.math.log(pi + 1e-8), axis=1))
                    actor_loss = policy_loss - entropy_coef * entropy

                    v_pred = tf.squeeze(critic(mb_states), axis=1)
                    critic_loss = tf.reduce_mean(tf.square(mb_ret - v_pred))

                g_a = tape_a.gradient(actor_loss, actor.trainable_variables)
                g_c = tape_c.gradient(critic_loss, critic.trainable_variables)
                # optional: clip gradients
                g_a = [tf.clip_by_norm(g, 0.5) if g is not None else None for g in g_a]
                g_c = [tf.clip_by_norm(g, 0.5) if g is not None else None for g in g_c]
                opt_actor.apply_gradients(zip(g_a, actor.trainable_variables))
                opt_critic.apply_gradients(zip(g_c, critic.trainable_variables))

        ep_reward = float(tf.reduce_sum(rewards))
        if ep_reward > best_reward:
            best_reward = ep_reward
            best_path = visited

    return best_path, best_reward

def evaluate_ppo(df_poi_it, df_crowding, df_poi_time_travel, df_weather, group_data):
    # env + dims from env (robust)  :contentReference[oaicite:0]{index=0}
    env = poi_env(df_poi_it, df_crowding, df_poi_time_travel)
    BASE_STATE = len(env.poi_set) + 2
    WEATHER_DIM = 2
    input_dim = BASE_STATE + WEATHER_DIM
    output_dim = len(env.poi_set)

    actor = PPOActor(input_dim, output_dim)
    critic = PPOCritic(input_dim)
    opt_actor = optimizers.Adam(1e-3)
    opt_critic = optimizers.Adam(1e-3)

    # inputs (aligned with main.py time computation)  :contentReference[oaicite:1]{index=1}
    poi_start = group_data['poi'].iloc[0]
    date_input = datetime.strptime(group_data['data_visita'].iloc[0], '%Y-%m-%d')
    first_visit_time = datetime.strptime(group_data['ora_visita'].iloc[0], '%H:%M:%S')
    last_visit_time  = datetime.strptime(group_data['ora_visita'].iloc[-1], '%H:%M:%S')
    last_poi = group_data['poi'].iloc[-1]
    mask = df_poi_it['id'].astype(str) == str(last_poi)
    last_poi_visit_mins = int(df_poi_it.loc[mask, 'Time_Visit'].iloc[0]) if mask.any() else 0
    hours = (last_visit_time + timedelta(minutes=last_poi_visit_mins)).hour - first_visit_time.hour
    time_input = int(max(0, hours))

    # weather and training
    temp, rain = get_weather(date_input, df_weather)
    best_path, best_reward = train_ppo(env, actor, critic, opt_actor, opt_critic,
                                       poi_start, time_input, date_input,
                                       temp=temp, rain=rain, episodes=10)

    # recompute stats on best_path (fresh env)
    env_eval = poi_env(df_poi_it, df_crowding, df_poi_time_travel)
    env_eval.reset(poi_start, timedelta(hours=time_input), date_input)
    for a in best_path:
        _, _, _ = env_eval.step(a)
    total_time_visit, total_time_distance, total_time_crowd, time_left = env_eval.time_stats()

    # popular POI visited — keep consistent with A2C/DQN summary  :contentReference[oaicite:2]{index=2}
    if 'popularity' in df_poi_it.columns:
        popular_poi = df_poi_it.sort_values('popularity', ascending=False)['id'].values[:3]
    else:
        popular_poi = df_poi_it.sort_values('Time_Visit', ascending=False)['id'].values[:3]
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
        'rain': rain,
    }