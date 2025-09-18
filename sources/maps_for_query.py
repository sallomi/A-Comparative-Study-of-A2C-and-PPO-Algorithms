# maps_for_query.py
from datetime import datetime, timedelta
import folium
import pandas as pd
import math
import osmnx as ox
import networkx as nx
import numpy as np

from PoiEnv import poi_env
from collections import deque
from tensorflow.keras import Sequential, layers

# ======  CONFIGURE YOUR QUERY (edit freely)  ======
QUERY = dict(
    date="2023-03-05",
    start_time="10:30",
    start_poi=49,       # Arena
    avail_hours=5,
    mode="walk"         # or "bike"
)

# ======  LOAD THE SAME DATA YOU LOAD IN main.py  ======
df_poi_it = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/poi_it.csv",
                        usecols=['id', 'latitude', 'longitude', 'Time_Visit', 'max_crowd'])
df_crowding = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/log_crowd.csv",
                          usecols=['data', 'val_stim', 'poi']).sort_values(by=['data','poi'])
df_walk = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/poi_time_travel.csv")
df_bike = pd.read_csv("C:/Users/Dell/Desktop/itinerary-drl/data/bike_poi_time_travel.csv")
df_poi_time_travel = df_walk if QUERY["mode"] == "walk" else df_bike

# ---------- OSMnx helpers (define BEFORE using them) ----------
def _deg_buffers(lat_c, buf_m):
    deg_per_m_lat = 1 / 111_320.0
    deg_per_m_lon = 1 / (111_320.0 * math.cos(math.radians(lat_c)))
    return buf_m * deg_per_m_lat, buf_m * deg_per_m_lon

def build_graph_from_pois(poi_df, mode="walk", buffer_m=1500):
    min_lat, max_lat = poi_df["latitude"].min(), poi_df["latitude"].max()
    min_lon, max_lon = poi_df["longitude"].min(), poi_df["longitude"].max()
    lat_buf, lon_buf = _deg_buffers((min_lat + max_lat) / 2.0, buffer_m)
    north, south = max_lat + lat_buf, min_lat - lat_buf
    east, west   = max_lon + lon_buf, min_lon - lon_buf

    # try positional then keyword, then fallback to point
    try:
        G = ox.graph_from_bbox(north, south, east, west, network_type=mode, simplify=True)
    except TypeError:
        try:
            G = ox.graph_from_bbox(north=north, south=south, east=east, west=west,
                                   network_type=mode, simplify=True)
        except Exception:
            center = ((min_lat + max_lat) / 2.0, (min_lon + max_lon) / 2.0)
            G = ox.graph_from_point(center_point=center, dist=max(buffer_m, 2000),
                                    network_type=mode, simplify=True)
    # ensure lengths
    try:
        first_edge = next(iter(G.edges(data=True)))[-1]
        if "length" not in first_edge:
            if hasattr(ox, "distance") and hasattr(ox.distance, "add_edge_lengths"):
                G = ox.distance.add_edge_lengths(G)
            else:
                G = ox.add_edge_lengths(G)
    except StopIteration:
        pass
    return G

def nearest_node(G, lon, lat):
    if hasattr(ox, "distance") and hasattr(ox.distance, "nearest_nodes"):
        return ox.distance.nearest_nodes(G, X=lon, Y=lat)
    return ox.nearest_nodes(G, X=lon, Y=lat)

def route_coords(G, a_latlon, b_latlon):
    """Return list of (lat, lon) following the street network from A to B."""
    (la1, lo1), (la2, lo2) = a_latlon, b_latlon
    u = nearest_node(G, lo1, la1)
    v = nearest_node(G, lo2, la2)
    route = nx.shortest_path(G, u, v, weight="length")
    pts = [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in route]
    return pts

# Build the street graph ONCE (global) so make_map can use it
G_STREETS = build_graph_from_pois(
    df_poi_it,
    mode=("bike" if QUERY["mode"] == "bike" else "walk"),
    buffer_m=1500
)

# ----------------- Simple built-in baselines -----------------
def _popularity_of(env, poi):
    row = env.df_poi_it.loc[env.df_poi_it['id'] == poi]
    if row.empty:
        return 0.0
    return float(row['Time_Visit'].values[0])

def greedy_baseline(env, use_context_wait: bool):
    seq = []
    while True:
        candidates = list(env.action_space)
        if not candidates:
            break
        best_poi, best_score = None, -1e18
        for poi in candidates:
            travel = env.calc_distance(poi)                    # minutes
            wait   = env.crowding_wait(poi) if use_context_wait else 0.0
            visit  = env.poi_time_visit[poi]                   # minutes
            min_required = travel + wait + max(visit/3.0, 1.0)
            if env.timeleft.total_seconds()/60.0 < min_required:
                continue
            pop = _popularity_of(env, poi)
            score = pop - (travel + (wait if use_context_wait else 0.0))
            if score > best_score:
                best_score, best_poi = score, poi
        if best_poi is None:
            break
        _, _, done = env.step(best_poi)
        seq.append(best_poi)
        if done:
            break
    return seq, None

# --- Real times from your matrix (walk/bike) ---
def leg_minutes_from_matrix(a, b, df_matrix):
    row = df_matrix[(df_matrix['poi_start'] == a) & (df_matrix['poi_dest'] == b)]
    return float(row['time_travel'].iloc[0]) if not row.empty else None

def total_minutes_from_matrix(seq, df_matrix):
    tot = 0.0
    for u, v in zip(seq, seq[1:]):
        m = leg_minutes_from_matrix(u, v, df_matrix)
        if m is not None:
            tot += m
    return tot

def minutes_to_km(minutes, mode):
    speed_kmh = 4.8 if mode == "walk" else 15.0
    return minutes * speed_kmh / 60.0

# --- HISTORY (B-H) helper ---
def build_historical_sequence(env, query, df_poi_test_path="C:/Users/Dell/Desktop/itinerary-drl/data/data_2023.csv"):
    df_hist = pd.read_csv(df_poi_test_path, usecols=["id_veronacard", "data_visita", "ora_visita", "poi"])
    date_str   = query["date"]
    start_poi  = query["start_poi"]
    avail_hours= query["avail_hours"]

    df_day = df_hist[df_hist["data_visita"] == date_str].copy()
    if df_day.empty:
        target_weekday = datetime.strptime(date_str, "%Y-%m-%d").weekday()
        df_hist["weekday"] = pd.to_datetime(df_hist["data_visita"], errors="coerce").dt.weekday
        df_day = df_hist[df_hist["weekday"] == target_weekday].copy()
    if df_day.empty:
        return [], None

    groups = df_day.groupby(["id_veronacard", "data_visita"])
    candidates = []
    for (vc, dstr), g in groups:
        g = g.sort_values(["ora_visita"]).reset_index(drop=True)
        if len(g) == 0: 
            continue
        idx = (g["poi"].values == start_poi).nonzero()[0]
        if len(idx) == 0:
            continue
        s = idx[0]
        seq = g["poi"].tolist()[s:]
        if len(seq) >= 1:
            candidates.append((vc, dstr, seq))
    if not candidates:
        for (vc, dstr), g in groups:
            g = g.sort_values(["ora_visita"]).reset_index(drop=True)
            seq = g["poi"].tolist()
            if len(seq) >= 1:
                candidates.append((vc, dstr, seq))
    if not candidates:
        return [], None

    def score(c):
        _, _, seq = c
        return (start_poi in seq, len(seq))
    candidates.sort(key=score, reverse=True)
    _, chosen_date, raw_seq = candidates[0]

    date_obj = datetime.strptime(chosen_date + " " + query["start_time"], "%Y-%m-%d %H:%M")
    env.reset(start_poi, timedelta(hours=avail_hours), date_obj)
    seq = []
    for poi in raw_seq:
        if poi in env.action_space:
            _, _, done = env.step(poi)
            seq.append(poi)
            if done:
                break
    return seq, None

def crowd_color_from_wait(wait_minutes):
    if wait_minutes is None:
        return "green"
    if wait_minutes < 12:
        return "green"     # quite empty
    if wait_minutes < 30:
        return "#FFD200"   # yellow
    return "red"           # overcrowded

def build_env_for_query():
    date_obj = datetime.strptime(QUERY["date"] + " " + QUERY["start_time"], "%Y-%m-%d %H:%M")
    env = poi_env(df_poi_it, df_crowding, df_poi_time_travel)
    env.reset(QUERY["start_poi"], timedelta(hours=QUERY["avail_hours"]), date_obj)
    return env

# ----- RL wrappers (short runs just to get a sequence for the map)
def run_a2c_for_query(env):
    try:
        from tensorflow.keras import optimizers
        from poi_itinerary_with_a2c_tf import Actor, Critic, train_a2c
    except Exception as e:
        print("[A2C] skipped:", e)
        return [], None
    BASE_STATE = len(env.poi_set) + 2
    input_dim  = BASE_STATE
    output_dim = len(env.poi_set)
    actor = Actor(input_dim, output_dim)
    critic= Critic(input_dim)
    opt_a = optimizers.Adam(1e-3)
    opt_c = optimizers.Adam(1e-3)
    date_obj = datetime.strptime(QUERY["date"] + " " + QUERY["start_time"], "%Y-%m-%d %H:%M")
    best_path, _ = train_a2c(env, actor, critic, opt_a, opt_c,
                             poi_start=QUERY["start_poi"],
                             time_input=QUERY["avail_hours"],
                             date_input=date_obj,
                             temp=None, rain=None,
                             episodes=50, gamma=0.99)
    return best_path, None

def _init_q_model(input_dim, output_dim):
    m = Sequential([
        layers.Dense(15, input_dim=input_dim, activation="relu"),
        layers.Dense(15, activation="relu"),
        layers.Dense(15, activation="relu"),
        layers.Dense(15, activation="relu"),
        layers.Dense(15, activation="relu"),
        layers.Dense(output_dim, activation="linear"),
    ])
    m.compile(loss="mse", optimizer="adam")
    return m

def run_dqn_for_query(env, episodes=50, batch_size=32, gamma=0.96):
    poi_len = len(env.poi_set)
    model = _init_q_model(poi_len + 2, poi_len)
    epsilon, eps_min, eps_decay = 1.0, 0.01, 0.997
    best_path, best_reward = [], -1e18

    m2p = env.map_from_action_to_poi
    p2m = env.map_from_poi_to_action

    for _ in range(episodes):
        s = env.reset(QUERY["start_poi"], timedelta(hours=QUERY["avail_hours"]),
                      datetime.strptime(QUERY["date"]+" "+QUERY["start_time"], "%Y-%m-%d %H:%M")).astype(np.float32)
        done, path, ep_reward = False, [], 0.0
        memory = deque(maxlen=256)

        while not done and len(env.action_space) > 0:
            if np.random.rand() < epsilon:
                a_poi = list(env.action_space)[0] if len(env.action_space)==1 else np.random.choice(list(env.action_space))
                a_idx = p2m[a_poi]
            else:
                q = model.predict(s.reshape(1, poi_len + 2).astype(np.float32), verbose=0)[0]
                for i in range(poi_len):
                    if m2p[i] not in env.action_space:
                        q[i] = -1e9
                a_idx = int(np.argmax(q))
                a_poi = m2p[a_idx]

            s1, r, done = env.step(a_poi)
            s1 = s1.astype(np.float32)
            memory.append((s, a_idx, s1, r, done, env.action_space.copy()))
            path.append(a_poi)
            ep_reward += r
            s = s1
            epsilon = max(eps_min, epsilon * eps_decay)

            mb = list(memory)[-min(batch_size, len(memory)):]
            for (S, A, S1, R, D, act_space1) in mb:
                target = model.predict(S.reshape(1, poi_len + 2).astype(np.float32), verbose=0)[0]
                if D:
                    target[A] = R
                else:
                    q1 = model.predict(S1.reshape(1, poi_len + 2).astype(np.float32), verbose=0)[0]
                    for i in range(poi_len):
                        if m2p[i] not in act_space1:
                            q1[i] = -1e9
                    target[A] = R + gamma * np.max(q1)
                model.fit(S.reshape(1, poi_len + 2).astype(np.float32),
                          target.reshape(1, -1).astype(np.float32),
                          epochs=1, verbose=0)

        if ep_reward > best_reward:
            best_reward, best_path = ep_reward, path[:]

    return best_path, None

def run_ppo_for_query(env):
    try:
        from tensorflow.keras import optimizers
        from poi_itinerary_with_ppo_tf import PPOActor, PPOCritic, train_ppo
    except Exception as e:
        print("[A2C] skipped:", e)
        return [], None
    BASE_STATE = len(env.poi_set) + 2
    input_dim  = BASE_STATE
    output_dim = len(env.poi_set)
    actor = PPOActor(input_dim, output_dim)
    critic= PPOCritic(input_dim)
    opt_a = optimizers.Adam(1e-3)
    opt_c = optimizers.Adam(1e-3)
    date_obj = datetime.strptime(QUERY["date"] + " " + QUERY["start_time"], "%Y-%m-%d %H:%M")
    best_path, _ = train_ppo(env, actor, critic, opt_a, opt_c,
                             poi_start=QUERY["start_poi"],
                             time_input=QUERY["avail_hours"],
                             date_input=date_obj,
                             temp=None, rain=None,
                             episodes=50)
    return best_path, None

def solve_one(env, strategy):
    if strategy == "B-H":
        seq, occ = build_historical_sequence(env, QUERY)
    elif strategy == "B-DP":
        seq, occ = greedy_baseline(env, use_context_wait=False)
    elif strategy == "B-CDP":
        seq, occ = greedy_baseline(env, use_context_wait=True)
    elif strategy == "A2C":
        seq, occ = run_a2c_for_query(env)
    elif strategy == "PPO":
        seq, occ = run_ppo_for_query(env)
    elif strategy == "DQN":
        seq, occ = run_dqn_for_query(env)
    else:
        raise ValueError(strategy)

    if not seq:
        return None

    coords  = [env.poi_position[p] for p in seq]
    mins = total_minutes_from_matrix(seq, df_poi_time_travel)
    km   = minutes_to_km(mins, QUERY["mode"])
    letters = [chr(ord('A')+i) for i in range(len(seq))]

    # recompute waits per step for coloring
    waits = []
    date_obj = datetime.strptime(QUERY["date"] + " " + QUERY["start_time"], "%Y-%m-%d %H:%M")
    fake_env = poi_env(df_poi_it, df_crowding, df_poi_time_travel)
    fake_env.reset(QUERY["start_poi"], timedelta(hours=QUERY["avail_hours"]), date_obj)
    for poi in seq:
        _, _, _ = fake_env.step(poi)
        waits.append(fake_env.total_time_crowd - sum(waits))  # delta crowd per step

    return dict(seq=seq, coords=coords, km=km, mins=mins, letters=letters, waits=waits)

def make_map(result, title):
    lat0, lon0 = result["coords"][0]
    m = folium.Map(location=[lat0, lon0], zoom_start=15)

    # Draw each leg using the network route
    for i in range(len(result["seq"]) - 1):
        a = result["coords"][i]
        b = result["coords"][i+1]
        try:
            leg_pts = route_coords(G_STREETS, a, b)
            folium.PolyLine(leg_pts, weight=5).add_to(m)
        except Exception:
            folium.PolyLine([a, b], weight=5, dash_array="5,6").add_to(m)

    # Markers with crowd color (gray for start)
    for i, (poi, (lat, lon)) in enumerate(zip(result["seq"], result["coords"])):
        if i == 0:
            fill = "gray"
        else:
            w = result["waits"][i-1] if (i-1) < len(result["waits"]) else None
            fill = crowd_color_from_wait(w)
        folium.CircleMarker(
            [lat, lon], radius=10, color=fill, weight=2,
            fill=True, fill_color=fill, fill_opacity=0.9,
            tooltip=f"{result['letters'][i]} • POI {poi}"
        ).add_to(m)

    caption = f"{title} — total {result['km']:.1f} km (~{int(result['mins'])} min {QUERY['mode']})"
    folium.map.Marker(
        [lat0, lon0],
        icon=folium.DivIcon(html=f"<div style='font-size:14px;background:white;padding:4px'>{caption}</div>")
    ).add_to(m)

    return m

def main():
    env = build_env_for_query()   # returns only env (G_STREETS is global)
    jobs = [("A2C","D-RL (A2C)"),
            ("PPO","D-RL (PPO)"),
            ("DQN","D-RL (DQN)"),
            ("B-DP","B-DP"),
            ("B-CDP","B-CDP"),
            ("B-H","B-H (historical)")]
    for key, label in jobs:
        try:
            env_i = build_env_for_query()   # fresh env per job
            res = solve_one(env_i, key)
            if not res:
                print(f"[{key}] skipped (no sequence).")
                continue
            m = make_map(res, label)
            out = f"map_{key}.html"
            m.save(out)
            print("saved", out)
        except Exception as e:
            print(f"[{key}] error:", e)

if __name__ == "__main__":
    main()
