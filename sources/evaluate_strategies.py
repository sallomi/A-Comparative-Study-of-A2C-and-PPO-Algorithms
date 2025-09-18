
import pandas as pd
from utils import arp_measure, gini_measure

ALLOWED_HOURS = {4, 5, 6, 7, 8, 9}

def evaluate_strategies(df_poi_it, df_crowding, df_weather_test, df_poi_test, df_poi_time_travel, mode_label,
                        itinerary_dqn, itinerary_a2c,itinerary_ppo, itinerary_h, itinerary_dp, itinerary_cdp):
    strategies = {
        'D-RL': itinerary_dqn,
        'A2C': itinerary_a2c,
        'PPO': itinerary_ppo,
        'B-H': itinerary_h,
        'B-DP': itinerary_dp,
        'B-CDP': itinerary_cdp
    }

    list_poi = list(df_poi_it['id'].values)
    summary_rows = []

    for strategy_name, df in strategies.items():
        if df is None or df.empty:
            continue
        required = {'time_input', 'time_visit', 'time_distance', 'time_crowd', 'time_left', 'reward', 'itinerary'}
        if not required.issubset(df.columns):
            continue
    
        for time_input in sorted(x for x in df['time_input'].dropna().unique() if x in ALLOWED_HOURS):
            group = df[df['time_input'] == time_input]
            if group.empty:
                continue

            total_time = time_input * 60
            vt = (group['time_visit'].mean() / total_time) * 100
            mt = (group['time_distance'].mean() / total_time) * 100
            qt = (group['time_crowd'].mean() / total_time) * 100
            rt = (group['time_left'].mean() / total_time) * 100
            rw = group['reward'].mean()
            
            itineraries = list(group['itinerary'].values)
            arp = arp_measure(list_poi, itineraries)
            g   = gini_measure(list_poi, itineraries)
            
            row={
                'Visit Time (h)': time_input,
                'Strategy': strategy_name,
                'VT (%)': round(vt, 2),
                'MT (%)': round(mt, 2),
                'QT (%)': round(qt, 2),
                'RT (%)': round(rt, 2),
                'RW': round(rw, 2),
                'ARP': round(arp, 2),
                'G': round(g, 2),
                'Mode': mode_label
            }
            if 'popular_poi_visited' in group.columns:
                row['Popular3 Visited (avg)'] = round(group['popular_poi_visited'].mean(), 2)
            if 'poi_len' in group.columns:
                row['Itinerary Len (avg)'] = round(group['poi_len'].mean(), 2)
            if 'rain' in group.columns:
                rain_vals = group['rain'].astype(str).str.lower()
                row['Rain Share'] = round((rain_vals == 'rain').mean(), 2)
            if 'temp' in group.columns:
                row['Temp (avg)'] = round(group['temp'].mean(), 1)
            summary_rows.append(row)

    return pd.DataFrame(summary_rows)
