from datetime import *
from math import ceil
import numpy as np
import utils


class poi_env:
    """
    Environment for POI itinerary planning.

    State vector layout (length = 2 + N_POI):
        [0]   = current POI id
        [1]   = elapsed minutes since start (int)
        [2:]  = visited one-hot over POIs, ordered by self.poi_ids / neural_poi_map
    """
    def __init__(self, df_poi_it, df_crowding, df_poi_time_travel):#(self, date, df_poi_it, df_crowding, df_poi_time_travel):
        # --- Keep a deterministic POI order for mapping/actions ---
        self.df_poi_it = df_poi_it
        self.df_crowding = df_crowding
        self.df_poi_time_travel = df_poi_time_travel
        
        # IMPORTANT: use the dataframe order to build the neural action mapping
        # so A2C/PPO/DQN all agree on index↔POI.
        self.poi_ids = list(df_poi_it['id'].tolist())
        self.poi_set = set(self.poi_ids)
        self.action_space = set(self.poi_ids)  # available POIs to move to
        
        self.map_from_poi_to_action, self.map_from_action_to_poi = utils.neural_poi_map(self.poi_ids)
        # Build lookup dicts
        poi_position = {}
        poi_time_visit = {}
        # Expect columns: id, latitude, longitude, Time_Visit, max_crowd
        for row in df_poi_it.itertuples(index=False):
            # row fields follow the column order; safer to index by column names
            poi_id = getattr(row, "id")
            lat = getattr(row, "latitude")
            lon = getattr(row, "longitude")
            tvisit = getattr(row, "Time_Visit")
            poi_position[poi_id] = (lat, lon)
            poi_time_visit[poi_id] = int(tvisit)

        self.poi_time_visit = poi_time_visit    # visit time per POI (minutes)
        self.poi_position = poi_position        # (lat, lon)  

        # STATS
        self.total_time_visit = 0
        self.total_time_crowd = 0
        self.total_time_distance = 0
        
        # Episode state
        self.state = None         # ndarray: [current_poi, elapsed_min, visited_one_hot...]
        self.timeleft = None      # timedelta
        self.explored = set()     # visited POIs
        self.poi_date = None      # datetime of tour start

    def reset(self, initial_poi, total_time: timedelta, date: datetime):
        """Reset environment for a new episode/day."""
        # Available actions: you may move also to the starting POI (to account its visit time)
        self.action_space = self.poi_set.copy()

        # Build base state
        self.state = np.array([initial_poi, 0], dtype=object)  # keep POI id as object, elapsed as int
        # Pad with zeros for visited one-hot
        self.state = np.pad(self.state, (0, len(self.poi_set)), mode='constant')

        self.poi_date = date
        self.timeleft = total_time
        self.explored = set()

        # Reset stats
        self.total_time_visit = 0
        self.total_time_crowd = 0
        self.total_time_distance = 0

        return self.state.copy()   

    # Mi muovo da un poi A ad un poi B
    def step(self, poi_dest):
        """
        Move from current POI to poi_dest, accumulate:
          - walking/biking time
          - crowding queue time
          - visit time (truncated if time runs out)
        Returns: (new_state, reward, done)
        """
        # Travel & queue
        time_distance = self.calc_distance(poi_dest)
        time_crowd = self.crowding_wait(poi_dest)
        time_left_min = self.timeleft.total_seconds() / 60.0

        # Visit time: cap to remaining time after distance+queue
        if (time_crowd + time_distance + self.poi_time_visit[poi_dest]) > time_left_min:
            if (time_crowd + time_distance) > time_left_min:
                time_visit = max(0, time_left_min)  # can only “arrive” and stop
            else:
                time_visit = time_left_min - (time_crowd + time_distance)
        else:
            time_visit = self.poi_time_visit[poi_dest]

        # Accumulate stats
        self.total_time_distance += time_distance
        self.total_time_crowd += time_crowd
        self.total_time_visit += time_visit

        # Reward (same formula as your original)
        factor_base = 0
        denom = (time_crowd + time_distance + max(time_visit, 1e-9))
        reward = factor_base + (time_visit / denom) * (time_visit / 5.0)

        # Update sets
        if poi_dest in self.action_space:
            self.action_space.remove(poi_dest)
        self.explored.add(poi_dest)

        # Update state vector
        self.state[0] = poi_dest
        # visited one-hot
        a_idx = self.map_from_poi_to_action.get(poi_dest, None)
        if a_idx is not None:
            self.state[2 + a_idx] = 1

        # Advance time
        time_total = time_distance + time_crowd + time_visit
        self.timeleft = timedelta(minutes=(time_left_min - time_total))
        self.state[1] = int(self.state[1]) + int(time_total)

        # Filter action_space by feasibility (enough time to make it worthwhile)
        done_temp = False
        for poi in list(self.action_space):
            self.poi_available(poi)
        if len(self.action_space) == 0:
            done_temp = True
            # Penalty if we finished with leftover time
            if self.timeleft.total_seconds() > 0:
                reward = reward - self.timeleft.total_seconds() / 1200.0

        return self.state.copy(), float(reward), done_temp


    # ---------- Helpers ----------
    def poi_available(self, poi_dest):
        """
        Remove poi_dest from action_space if there isn't enough remaining time to
        travel+queue and enjoy at least 1/3 of its visit duration.
        """
        time_travel = self.calc_distance(poi_dest)
        time_queue = self.crowding_wait(poi_dest)
        minimum_time = ceil(self.poi_time_visit[poi_dest] / 3)
        time_needed = time_travel + time_queue + minimum_time
        if (self.timeleft.total_seconds() / 60.0) < time_needed:
            if poi_dest in self.action_space:
                self.action_space.remove(poi_dest)
                
                
    def crowding_wait(self, poi_dest):
        """
        Estimate queue time using df_crowding at the current bucket (8:00, 12:00, 16:00).
        Fallback: 15 minutes if missing/NaN.
        """
        date_c = timedelta(minutes=int(self.state[1])) + self.poi_date

        if date_c.hour < 12:
            crowd_range = date_c.replace(hour=8, minute=0, second=0)
        elif date_c.hour < 16:
            crowd_range = date_c.replace(hour=12, minute=0, second=0)
        else:
            crowd_range = date_c.replace(hour=16, minute=0, second=0)

        row = self.df_crowding.loc[
            (self.df_crowding['poi'] == poi_dest) &
            (self.df_crowding['data'] == str(crowd_range))
        ]['val_stim'].values

        if len(row) == 0:
            return 15
        est = row[0]
        if est is None or (isinstance(est, float) and np.isnan(est)):
            return 15

        # queue time (minutes)
        max_crowd = self.df_poi_it.loc[(self.df_poi_it['id'] == poi_dest), "max_crowd"].values
        if len(max_crowd) == 0 or max_crowd[0] in (0, None) or (isinstance(max_crowd[0], float) and np.isnan(max_crowd[0])):
            # avoid divide-by-zero if metadata is missing
            return 15
        crowd_wait = ((self.poi_time_visit[poi_dest] / 2.0) * est) / max_crowd[0]
        return int(ceil(crowd_wait))
    
    

    def calc_distance(self, poi_dest):
        """
        Travel time (minutes) from current poi to poi_dest using df_poi_time_travel.
        Fallback: 0 if edge missing (keeps behavior compatible with your data generation).
        """
        cur = self.state[0]
        df_tmp = self.df_poi_time_travel.loc[
            (self.df_poi_time_travel['poi_start'] == cur) &
            (self.df_poi_time_travel['poi_dest'] == poi_dest)
        ]
        if df_tmp.empty:
            return 0
        # column name is 'time_travel' in both walk & bike CSVs
        try:
            return int(round(float(df_tmp['time_travel'].iloc[0])))
        except Exception:
            # maintain previous fallback (indexing by position) if columns differ
            return int(df_tmp.to_numpy()[0][2])

    def time_stats(self):
        """Return (visit_min, distance_min, queue_min, time_left_min)."""
        return (
            float(self.total_time_visit),
            float(self.total_time_distance),
            float(self.total_time_crowd),
            float(self.timeleft.total_seconds() / 60.0),
        )

    def current_time(self):
        """Absolute timestamp (datetime) at current state."""
        return timedelta(minutes=int(self.state[1])) + self.poi_date

    # ---------- NEW: mask for PPO ----------
    def get_action_mask(self):
        """
        Return a length-N action mask aligned with neural_poi_map(self.poi_ids):
        1.0 for valid (available & feasible) actions, 0.0 otherwise.
        """
        n_actions = len(self.poi_ids)
        mask = np.zeros(n_actions, dtype=np.float32)
        for poi in self.action_space:
            idx = self.map_from_poi_to_action.get(poi, None)
            if idx is not None:
                mask[idx] = 1.0
        return mask