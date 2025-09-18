###########################################
import numpy as np
import pandas as pd
import random
from tensorflow import keras
from tensorflow.keras import layers
from datetime import *
import time
from collections import deque
from evaluate_strategies import evaluate_strategies
from poi_itinerary_with_a2c_tf import evaluate_a2c
from poi_itinerary_with_ppo_tf import evaluate_ppo

from PoiEnv import poi_env 
from utils import *

#############################################
################ LOAD # DATA ################
#############################################

# Latitude, Longitude, Time visit
df_poi_it = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/poi_it.csv", usecols=['id', 'latitude', 'longitude', 'Time_Visit', 'max_crowd'])

# POI occupation grouped by day and time slots
df_crowding = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/log_crowd.csv", usecols=['data', 'val_stim', 'poi']).sort_values(by=['data', 'poi'])

# Load travel times
df_poi_time_travel_walk = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/poi_time_travel.csv")
df_poi_time_travel_bike = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/bike_poi_time_travel.csv")

# SELECT travel mode here
mode = "walk"  # or "bike"
df_poi_time_travel = df_poi_time_travel_walk if mode == "walk" else df_poi_time_travel_bike

# weather condition during 2022 [temperature,rain]
df_weather = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/weather_2022_processed.csv",usecols=['date','temp','rain'])
df_weather_test = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/weather_2023_processed.csv",usecols=['date','temp','rain'])

# data_all contains user visits
df_poi_train = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/data_train_2019_data.csv",
                            usecols=["id_veronacard","profilo","data_visita","ora_visita","sito_nome","poi"]).sort_values(
    ['id_veronacard', 'data_visita', 'ora_visita'])

df_poi_test = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/data_2023.csv",
                            usecols=["id_veronacard","profilo","data_visita","ora_visita","sito_nome","poi"]).sort_values(
    ['id_veronacard', 'data_visita', 'ora_visita'])

# POI popularity 
df_poi_popularity = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/poi_popularity_train.csv", usecols=['poi', 'popularity','position'])
df_poi_popularity_context = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/poi_popularity_ctx_train.csv", usecols=['temp','rain','poi','popularity','position'])

df_poi_popularity_test = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/poi_popularity_2023.csv", usecols=['poi', 'popularity','position'])
df_poi_popularity_context_test = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/poi_popularity_ctx_2023.csv", usecols=['temp','rain','poi','popularity','position'])


popular_poi = df_poi_popularity.sort_values(by=['popularity'], ascending=False)['poi'].values[:3]

# map POI->action
map_from_poi_to_action, map_from_action_to_poi = neural_poi_map()
def compute_time_input_hours(group_data, df_poi_it):
    # first/last timestamps from the user’s actual day
    first_visit_time = datetime.strptime(group_data['ora_visita'].iloc[0], '%H:%M:%S')
    last_visit_time  = datetime.strptime(group_data['ora_visita'].iloc[-1], '%H:%M:%S')
    # duration of the last POI visit (minutes) from poi_it table
    last_poi = group_data['poi'].iloc[-1]
    # make sure types align
    mask = df_poi_it['id'].astype(str) == str(last_poi)
    if mask.any():
        last_poi_visit_mins = int(df_poi_it.loc[mask, 'Time_Visit'].iloc[0])
    else:
        # fallback if metadata missing
        last_poi_visit_mins = 0
    # same formula used in H/DQN: include the last visit duration before taking .hour
    hours = (last_visit_time + timedelta(minutes=last_poi_visit_mins)).hour - first_visit_time.hour
    return int(max(0, hours))

def initialization_dn(layer_size, input_layer, output_layer):
    model = keras.Sequential()
    model.add(layers.Dense(layer_size, input_dim=input_layer, activation="relu"))
    model.add(layers.Dense(layer_size, activation="relu"))
    model.add(layers.Dense(layer_size, activation="relu"))
    model.add(layers.Dense(layer_size, activation="relu"))
    model.add(layers.Dense(layer_size, activation="relu"))
    model.add(layers.Dense(output_layer, activation="linear"))
    model.compile(loss="mean_squared_error", optimizer='adam')
    return model


def train_model(model, memory, batch_size, poi_set_len, last_set, gamma=0.96):
    size = min(batch_size, len(memory))
    mb = random.sample(memory, size)

    for [s, a, s_1, r, done, s_act_space, s1_act_space] in mb:
        state = s.reshape(1, poi_set_len + 2)
        target = model.predict(state, verbose=0)
        target = target[0]
        for i in range(poi_set_len):
            if map_from_action_to_poi[i] not in s_act_space:
                target[i] = 0
        if done == True:
            target[a] = r
        else:
            state_1 = s_1.reshape(1, poi_set_len + 2)
            predict_state_1 = model.predict(state_1, verbose=0)[0]
            for i in range(poi_set_len):
                if map_from_action_to_poi[i] not in s1_act_space:
                    predict_state_1[i] = 0
            max_q = max(predict_state_1)
            target[a] = r + max_q * gamma
        model.fit(state, np.array([target]), epochs=15, verbose=0)

    return model


def DQN(environment, neural_network, trials, batch_size, time_input, poi_start, date_input, 
        experience_buffer, epsilon_decay=0.997):
    
    if len(experience_buffer) > 100:
        experience_buffer = random.sample(experience_buffer, 100)
    epsilon = 1
    epsilon_min = 0.01
    score = 0
    score_queue = []
    score_max = 0
    best_journey = []
    best_trial = -1

    for trial in range(trials):
        s = environment.reset(poi_start, timedelta(hours=time_input), date_input)
        s_act_space = environment.action_space.copy()
        done = False
        score = 0
        visited_poi = []

        while done == False:
            if np.random.random() < epsilon:
                a = random.choices(list(environment.action_space), k=1)[0]
            else:
                state = s.reshape(1, len(environment.poi_set) + 2)
                prediction = neural_network.predict(state, verbose=0)
                for i in range(len(environment.poi_set)):
                    if map_from_action_to_poi[i] not in environment.action_space:
                        prediction[0][i] = -1000000
                a_index = prediction.argmax()
                a = map_from_action_to_poi[a_index]
            visited_poi.append(a)
            epsilon = max(epsilon_min, epsilon * epsilon_decay)
            s_1, r, done = environment.step(a)
            a = map_from_poi_to_action[a]
            s1_act_space = environment.action_space.copy()
            experience_buffer.append([s, a, s_1, r, done, s_act_space, s1_act_space])
            last_set = [s, a, s_1, r, done, s_act_space, s1_act_space]
            train_model(neural_network, experience_buffer, batch_size, len(environment.poi_set), last_set)
            s = s_1
            score += r
            s_act_space = s1_act_space.copy()

        if score > score_max:
            score_max = score
            best_journey = visited_poi.copy()
            best_trial = trial
        score_queue.append(score)

        print(f"Path from episode: {trial}  =  {visited_poi}")
        print("Episode: {:7.0f}, Score: {}, EPS: {:3.2f}".format(trial, score_queue[trial], epsilon))

    print("\n\n")
    print(f"[DRL] The better POI sequence is: {best_journey}")
    print(f"[DRL] Reward: {score_max}")
    print(f"[DRL] Episode number: {best_trial}")

    return neural_network, score_queue, best_journey

def context_distance_popularity_baseline(date_input, df_weather, time_input, poi_start,df_poi_time_travel_current, context=False):
    if context:
        str_summary = "BCDP"
        poi_popularity_ctx = df_poi_popularity_context.copy()
    else:
        str_summary = "BDP"
        poi_popularity = df_poi_popularity.copy()
    env = poi_env(df_poi_it,df_crowding,df_poi_time_travel_current)
    env.reset(poi_start , timedelta( hours = time_input ) ,date_input)
    if context:
        temp, rain = get_weather(date_input, df_weather)
        poi_popularity = poi_popularity_ctx[(poi_popularity_ctx['temp'] == temp) & 
                                            (poi_popularity_ctx['rain'] == rain)]
    done = False
    poi_len = 0
    visited_poi = [poi_start]
    reward = 0  
    while not done:
            last_poi_visited = env.state[0]
            distance_poi = df_poi_time_travel_current[(df_poi_time_travel_current['poi_start'] == last_poi_visited) & 
                                                (df_poi_time_travel_current['poi_dest'] != last_poi_visited) & df_poi_time_travel_current['poi_dest'].isin(env.action_space)].copy()
            distance_values = list(distance_poi['time_travel'].drop_duplicates().sort_values())

            distance_poi['points'] = distance_poi['time_travel'].apply(lambda x: distance_values.index(x)+1)
            distance_poi.rename(columns={'poi_dest': 'poi'}, inplace=True)
            choiche_poi = pd.merge(distance_poi, poi_popularity, on='poi', how='left')
            choiche_poi['tot'] = choiche_poi['points'] + choiche_poi['position']
            choiche_poi = choiche_poi.sort_values(by=['tot'], ascending=True)

            a = choiche_poi['poi'].values[0]
            
            _ , r, done = env.step(a)
            reward += r
            poi_len += 1
            visited_poi.append(a)

    total_time_visit, total_time_distance, total_time_crowd, time_left=env.time_stats()
    
    popular_poi_visited = len(set(visited_poi) & set(popular_poi))
        
    return reward, total_time_visit, total_time_distance, total_time_crowd, time_left, poi_len, popular_poi_visited, visited_poi

#############################################
############ TRAINING EXPBUFFER #############
#############################################

print("\n################## EXP BUFFER ##################\n")

df_poi_h = df_poi_train.copy()
print(f"Number of sample: {len(df_poi_h)}")

def run_all_strategies(df_poi_time_travel, mode_label, df_poi_h):
    from PoiEnv import poi_env
    from poi_itinerary_with_a2c_tf import evaluate_a2c
    from poi_itinerary_with_ppo_tf import evaluate_ppo

    itinerary_dqn = pd.DataFrame(columns=['id_veronacard', 'itinerary', 'reward', 'best_reward','time_visit', 'time_distance',
                                           'time_crowd', 'time_left', 'time_input', 'popular_poi_visited', 'poi_len','time_process','Mode'])
    itinerary_a2c = pd.DataFrame(columns=['id_veronacard', 'itinerary', 'reward', 'time_visit', 'time_distance',
                                           'time_crowd', 'time_left', 'time_input', 'popular_poi_visited', 'poi_len','Mode'])
    itinerary_ppo = pd.DataFrame(columns=['id_veronacard', 'itinerary', 'reward', 'time_visit', 'time_distance',
                                      'time_crowd', 'time_left', 'time_input', 'popular_poi_visited', 'poi_len','Mode'])

    itinerary_h = pd.DataFrame(columns=['id_veronacard', 'itinerary', 'reward', 'time_visit', 'time_distance',
                                         'time_crowd', 'time_left', 'time_input', 'popular_poi_visited', 'poi_len','Mode'])
    itinerary_dp = itinerary_h.copy()
    itinerary_cdp = itinerary_h.copy()
  
    # ====== EXP BUFFER FILLING (from training set, like before) ======
    grouped_df_h = df_poi_h.groupby(['id_veronacard', 'data_visita'])
    grouped_df_h = list(grouped_df_h)[:10] 

    env_h = poi_env(df_poi_it, df_crowding, df_poi_time_travel)

    poi_exp_b = df_poi_it['id'].values.astype(str).tolist()
    time_input_exp_b =  [str(x) for x in range(0, 7)]
    rain_exp_b = ['rain', 'no_rain']
    temp_exp_b = [str(x) for x in range(0, 5)]

    df_key_exp_buffer_h = pd.DataFrame({'poi': poi_exp_b})
    df_key_exp_buffer_h = df_key_exp_buffer_h.merge( pd.DataFrame({'time':time_input_exp_b}), how='cross')
    df_key_exp_buffer_h = df_key_exp_buffer_h.merge( pd.DataFrame({'temp':temp_exp_b}), how='cross')
    df_key_exp_buffer_h = df_key_exp_buffer_h.merge( pd.DataFrame({'rain':rain_exp_b}), how='cross')

    exp_buffer_h = {}
    for i in range(len(df_key_exp_buffer_h)):
        exp_buffer_h['+'.join(df_key_exp_buffer_h.loc[i].tolist())] = deque(maxlen=700)

    print(f"Number of users: {len(grouped_df_h)}")
    i_train = 0
    for (group_id, group_date), group_data in grouped_df_h:
        if len(group_data['poi'].values) != len(set(group_data['poi'].values)):
            continue
        poi_start_h = group_data['poi'].iloc[0]
        date_input_h = datetime.strptime(group_date, '%Y-%m-%d')

        # reset environment for each new user
        state = env_h.reset(poi_start_h, timedelta(hours=14), date_input_h)
        relative_start_time = 0
        insertable = True
        first_visit_time = None
        last_visit_time = None
        poi_len = 0

        for index, row in group_data.iterrows():
            if first_visit_time is None:
                first_visit_time = datetime.strptime(row['ora_visita'], '%H:%M:%S')
                last_visit_time = first_visit_time
                last_poi = row['poi']
            else:
                last_visit_time = datetime.strptime(row['ora_visita'], '%H:%M:%S')
                last_poi = row['poi']

        time_input = (last_visit_time + timedelta(minutes=env_h.poi_time_visit[last_poi])).hour - first_visit_time.hour

        temp_h, rain_h = get_weather(date_input_h, df_weather)
        key_exp_buff = '+'.join([str(poi_start_h), str(int(time_input / 2)), str(temp_h), str(rain_h)])

        buffer = exp_buffer_h.get(key_exp_buff)
        if not isinstance(buffer,deque):
            print(f"[SKIP] Invalid Buffer type for key: {key_exp_buff}")
            continue

        if len(buffer) >= 200:
            continue

        for index, row in group_data.iterrows():
            if row['poi'] not in env_h.explored:
                act_space = env_h.action_space.copy()
                new_state, reward, done = env_h.step(row['poi'])
                act_space_2 = env_h.action_space.copy()
                a = map_from_poi_to_action[row['poi']]
                buffer.append([state, a, new_state, reward, done, act_space, act_space_2])
                state = new_state

        env_h.timeleft = timedelta(minutes=0)

        exit = True
        for v in exp_buffer_h.values():
            if len(v) < 100:
                exit = False

        if exit:
            print('\nExperience buffer filled for all context\n')
            break

        i_train += 1
        if i_train % 1000 == 0:
            print(f"Processed {i_train}/{len(grouped_df_h)} - {i_train/len(grouped_df_h)*100}")

    # ====== BASELINES + DQN + A2C (from test set, like before) ======
    global_reward_h = global_reward_cdp = global_reward_dp = global_reward_dqn = global_best_reward_dqn = 0
    global_total_time_visit_h = global_total_time_visit_cdp = global_total_time_visit_dp = global_total_time_visit_dqn = 0
    global_total_time_distance_h = global_total_time_distance_cdp = global_total_time_distance_dp = global_total_time_distance_dqn = 0
    global_total_time_crowd_h = global_total_time_crowd_cdp = global_total_time_crowd_dqn = global_total_time_crowd_dp = 0
    global_time_left_h = global_time_left_cdp = global_time_left_dp = global_time_left_dqn = 0
    global_poi_len_h = global_poi_len_cdp = global_poi_len_dqn = global_poi_len_dp = 0
    popular_poi_visited_h = global_popular_poi_visited_cdp = global_popular_poi_visited_dp = global_popular_poi_visited_dqn =  0

    global_time_process_dqn = 0
    global_time_h = 0
    i_h = i_dqn = 0

    grouped_df_h = df_poi_test.groupby(['id_veronacard', 'data_visita']) 
    grouped_df_h = list(grouped_df_h)[:50]
    len_vc = len(grouped_df_h)
    print(f"Number of sample: {len_vc}")
    env_h = poi_env(df_poi_it, df_crowding, df_poi_time_travel)

    for (group_id, group_date), group_data in grouped_df_h:
        if len(list(group_data['poi'].values)) != len(set(group_data['poi'].values)):
            continue
        poi_start = group_data['poi'].iloc[0]
        date_input = datetime.strptime(group_date, '%Y-%m-%d')
        # Compute time_input once (hours available)
        time_input = compute_time_input_hours(group_data, df_poi_it)
        # Reset env for this user/day
        env_h.reset(poi_start, timedelta(hours=int(time_input)), date_input)

        # --- REPLAY the historical sequence (H baseline) ---
        reward_tot = 0
        for _, row in group_data.iterrows():
            poi = row['poi']
            if poi in env_h.action_space:
                _, r, _ = env_h.step(poi)
                reward_tot += r
        # Collect stats
        total_time_visit_h, total_time_distance_h, total_time_crowd_h, time_left_h = env_h.time_stats()
        visited_poi = env_h.explored.copy()
        poi_len = max(0, len(visited_poi) - 1)  # minus start POI if you count moves
        popular_poi_visited = len(set(visited_poi) & set(popular_poi))  # local value, not +=
        # Write row
        itinerary_h.loc[i_h] = [
        group_id,
        list(group_data['poi'].values),
        reward_tot,
        total_time_visit_h,
        total_time_distance_h,
        total_time_crowd_h,
        time_left_h,
        time_input,
        popular_poi_visited,
        poi_len,
        mode_label
        ]
        # Update aggregates / counters
        global_total_time_visit_h += total_time_visit_h
        global_total_time_distance_h += total_time_distance_h
        global_total_time_crowd_h += total_time_crowd_h
        global_time_left_h += time_left_h
        global_time_h += time_input*60
        global_reward_h += reward_tot
        
        global_poi_len_h += poi_len

        # DQN
        env_dqn = poi_env(df_poi_it,df_crowding,df_poi_time_travel)
        start_state_dqn = env_dqn.reset(poi_start, timedelta( hours = int(time_input) ) , date_input)
        n_actions=len(env_dqn.poi_set)
        state_dim=n_actions+2
        model = initialization_dn(layer_size=15, input_layer=state_dim, output_layer=n_actions)
        temp, rain = get_weather(date_input, df_weather_test)
        key_exp_buff = '+'.join([str(poi_start), str(int(time_input/2)), str(temp), str(rain)])
        experience_buffer_h = exp_buffer_h.get(key_exp_buff)
        
        if isinstance(experience_buffer_h, deque) and len(experience_buffer_h) > 0:
            experience_buffer_dqn = experience_buffer_h 
            start_dqn = time.time()
            model, score_dqn, best_journey = DQN(env_dqn, model, 7, 32, time_input, poi_start, date_input, experience_buffer_dqn)
            time_process_dqn = time.time() - start_dqn
            reward_dqn = float(np.mean(score_dqn))
            best_reward_dqn = float(np.max(score_dqn))
            global_reward_dqn += reward_dqn
            global_best_reward_dqn += best_reward_dqn
            total_time_visit_dqn, total_time_distance_dqn, total_time_crowd_dqn, time_left_dqn=env_dqn.time_stats()
            popular_poi_visited_dqn = len(set(best_journey) & set(popular_poi))
            global_popular_poi_visited_dqn += popular_poi_visited_dqn
            global_total_time_visit_dqn += total_time_visit_dqn
            global_total_time_distance_dqn += total_time_distance_dqn
            global_total_time_crowd_dqn += total_time_crowd_dqn
            global_time_left_dqn += time_left_dqn
            global_time_process_dqn += time_process_dqn
            itinerary_dqn.loc[i_dqn] = [group_id, list(best_journey), reward_dqn, best_reward_dqn, total_time_visit_dqn, total_time_distance_dqn, total_time_crowd_dqn, 
                             time_left_dqn, time_input, popular_poi_visited_dqn, len(best_journey), time_process_dqn,mode_label]
            i_dqn += 1
        else:
            print(f"[DQN] Missing/empty exp buffer for key: {key_exp_buff} — skipping only DQN.")

        # Distance-Popularity Baseline
        reward_dp, total_time_visit_dp, total_time_distance_dp, total_time_crowd_dp, time_left_dp, poi_len_dp, popular_poi_visited_dp, poi_visited_dp = context_distance_popularity_baseline(date_input, df_weather_test, time_input, poi_start,df_poi_time_travel,False)
        itinerary_dp.loc[len(itinerary_dp)] = [group_id, poi_visited_dp, reward_dp, total_time_visit_dp, total_time_distance_dp, total_time_crowd_dp, time_left_dp, time_input, popular_poi_visited_dp, poi_len_dp,mode_label]
        global_reward_dp += reward_dp
        global_total_time_visit_dp += total_time_visit_dp
        global_total_time_distance_dp += total_time_distance_dp
        global_total_time_crowd_dp += total_time_crowd_dp
        global_time_left_dp += time_left_dp
        global_poi_len_dp += poi_len_dp
        global_popular_poi_visited_dp += popular_poi_visited_dp

        # CTX Distance-Popularity Baseline
        reward_cdp, total_time_visit_cdp, total_time_distance_cdp, total_time_crowd_cdp, time_left_cdp, poi_len_cdp, popular_poi_visited_cdp, poi_visited_cdp = context_distance_popularity_baseline(date_input, df_weather_test, time_input, poi_start,df_poi_time_travel, True)
        itinerary_cdp.loc[len(itinerary_cdp)] = [group_id, poi_visited_cdp, reward_cdp, total_time_visit_cdp, total_time_distance_cdp, total_time_crowd_cdp, time_left_cdp, time_input, popular_poi_visited_cdp, poi_len_cdp,mode_label]
        global_reward_cdp += reward_cdp
        global_total_time_visit_cdp += total_time_visit_cdp
        global_total_time_distance_cdp += total_time_distance_cdp
        global_total_time_crowd_cdp += total_time_crowd_cdp
        global_time_left_cdp += time_left_cdp
        global_poi_len_cdp += poi_len_cdp
        global_popular_poi_visited_cdp += popular_poi_visited_cdp
        i_h += 1

        # ... You can add print_stats or progress updates here if needed ...

    # ================== A2C ==================
    print("\n################## A2C EVALUATION ##################\n")
    i_a2c = 0
    global_reward_a2c = 0
    global_total_time_visit_a2c = 0
    global_total_time_distance_a2c = 0
    global_total_time_crowd_a2c = 0
    global_time_left_a2c = 0
    global_popular_poi_visited_a2c = 0
    global_poi_len_a2c = 0

    grouped_df_a2c = df_poi_test.groupby(['id_veronacard', 'data_visita'])
    grouped_df_a2c = list(grouped_df_a2c)[:50]

    for (group_id, group_date), group_data in grouped_df_a2c:
        if len(group_data['poi'].values) != len(set(group_data['poi'].values)):
            continue

        try:
            result = evaluate_a2c(df_poi_it, df_crowding, df_poi_time_travel, df_weather_test, group_data)
            time_input = compute_time_input_hours(group_data, df_poi_it)
            itinerary_a2c.loc[i_a2c] = [group_id, result['itinerary'], result['reward'], result['time_visit'],
                                result['time_distance'], result['time_crowd'], result['time_left'],
                                time_input, result['popular_poi_visited'], result['poi_len'],mode_label]
            global_reward_a2c += result['reward']
            global_total_time_visit_a2c += result['time_visit']
            global_total_time_distance_a2c += result['time_distance']
            global_total_time_crowd_a2c += result['time_crowd']
            global_time_left_a2c += result['time_left']
            global_popular_poi_visited_a2c += result['popular_poi_visited']
            global_poi_len_a2c += result['poi_len']
            i_a2c += 1
        except Exception as e:
            print(f"[A2C ERROR] {group_id} - {group_date} skipped due to error: {e}")

    # ================== PPO ==================
    print("\n############### PPO EVALUATION #########\n")

    grouped_df_ppo = df_poi_test.groupby(['id_veronacard', 'data_visita'])
    grouped_df_ppo = list(grouped_df_ppo)[:50]

    for (group_id, group_date), group_data in grouped_df_ppo:
        if len(group_data['poi'].values) != len(set(group_data['poi'].values)):
            continue

        try:
            result = evaluate_ppo(df_poi_it, df_crowding, df_poi_time_travel, df_weather_test, group_data)
            time_input = compute_time_input_hours(group_data, df_poi_it)


            itinerary_ppo.loc[len(itinerary_ppo)] = [
                group_id, result['itinerary'], result['reward'], result['time_visit'],
                result['time_distance'], result['time_crowd'], result['time_left'],
                time_input, result['popular_poi_visited'], result['poi_len'],mode_label
            ]
            print(f"[PPO] {group_id} {group_date} reward={result['reward']}, VT={result['time_visit']}, MT={result['time_distance']}, itinerary={result['itinerary']}")
        except Exception as e:
            print(f'[PPO ERROR] {group_id} - {group_date} skipped due to error: {e}')
            
    return itinerary_dqn, itinerary_a2c, itinerary_ppo, itinerary_h, itinerary_dp, itinerary_cdp


# ================== RUN WALK =====================
itinerary_dqn_walk, itinerary_a2c_walk, itinerary_ppo_walk, itinerary_h_walk, itinerary_dp_walk, itinerary_cdp_walk = run_all_strategies(
    df_poi_time_travel_walk, "Walk", df_poi_train
)

# ================== RUN BIKE =====================
itinerary_dqn_bike, itinerary_a2c_bike, itinerary_ppo_bike, itinerary_h_bike, itinerary_dp_bike, itinerary_cdp_bike = run_all_strategies(
    df_poi_time_travel_bike, "Bike", df_poi_train
)

# ========== SUMMARY (WALK VS BIKE) ===============
summary_walk = evaluate_strategies(
    df_poi_it, df_crowding, df_weather_test, df_poi_test, df_poi_time_travel_walk, "Walk",
    itinerary_dqn_walk, itinerary_a2c_walk, itinerary_ppo_walk, itinerary_h_walk, itinerary_dp_walk, itinerary_cdp_walk
)

summary_bike = evaluate_strategies(
    df_poi_it, df_crowding, df_weather_test, df_poi_test, df_poi_time_travel_bike, "Bike",
    itinerary_dqn_bike, itinerary_a2c_bike, itinerary_ppo_bike, itinerary_h_bike, itinerary_dp_bike, itinerary_cdp_bike
)

summary_df = pd.concat([summary_walk, summary_bike], ignore_index=True)
summary_df.to_csv("C:/Users/Dell/Desktop/itinerary-drl/data/summary_walk_vs_bike_new.csv", index=False)
print("\n\n=========== WALK vs. BIKE STRATEGY COMPARISON ===========")
print(summary_df.to_string(index=False))
