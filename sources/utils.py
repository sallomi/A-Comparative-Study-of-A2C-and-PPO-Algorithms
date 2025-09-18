import holidays
from datetime import datetime
from typing import Iterable, Tuple, Dict, Optional, List, Union
from math import radians, sin, cos, asin, sqrt


def haversine_km(a, b):
    """a, b = (lat, lon) in degrees. Returns distance in km."""
    lat1, lon1 = a
    lat2, lon2 = b
    R = 6371.0  # Earth radius in km
    dlat = radians(lat2 - lat1)
    dlon = radians(lon2 - lon1)
    x = sin(dlat / 2) ** 2 + cos(radians(lat1)) * cos(radians(lat2)) * sin(dlon / 2) ** 2
    return 2 * R * asin(sqrt(x))

def path_km_and_minutes_from_coords(coords, mode="walk"):
    """
    Compute total path length (km) and approximate minutes
    for a list of coordinates [(lat, lon), (lat, lon), ...].

    mode="walk" → speed ~ 4.8 km/h
    mode="bike" → speed ~ 15 km/h
    """
    km = 0.0
    for (la1, lo1), (la2, lo2) in zip(coords, coords[1:]):
        km += haversine_km((la1, lo1), (la2, lo2))

    speed_kmh = 4.8 if mode == "walk" else 15.0
    minutes = 60.0 * km / max(speed_kmh, 1e-6)
    return km, minutes
# map each poi to an action with a number from 0 to (#POI - 1)
def neural_poi_map(all_poi: Optional[Iterable[int]] = None) -> Tuple[Dict[int, int], Dict[int, int]]:
    """
    Map between POI ids and action indices (0..N-1).

    - If `all_poi` is None, use the original hardcoded list (backward-compatible).
    - If provided, the order of `all_poi` defines the action index order.
      Use this to keep A2C/PPO aligned with env.poi_set.
    """    

    # POI ids
    if all_poi is None:
        all_poi = [42, 49, 52, 54, 58, 59, 61, 62, 63, 71, 75, 76, 201, 202, 300, 301, 302, 303]
    else:
        all_poi = list(all_poi)
    
    map_from_poi_to_action = {poi: i for i, poi in enumerate(all_poi)}
    map_from_action_to_poi = {i: poi for i, poi in enumerate(all_poi)}
    return map_from_poi_to_action, map_from_action_to_poi

def get_weather(
    date_input: datetime,
    df_weather,
    *,
    bucket_temp: bool = False,
    bucket_mod: int = 5
) -> Tuple[float, str]:
    """
    Return (temp, rain_flag) for the given date.

    - temp: float (or small bucket if bucket_temp=True)
    - rain_flag: 'rain' or 'no_rain' (normalized)

    If not found, returns (0.0, 'no_rain').
    """
    row = df_weather[df_weather['date'] == date_input.strftime("%Y-%m-%d")]
    if row.empty:
        return 0.0, 'no_rain'

    # Robust temp parsing
    temp_val = row['temp'].iloc[0]
    try:
        temp_f = float(temp_val)
    except Exception:
        temp_f = 0.0

    if bucket_temp:
        # Optional compact embedding (keeps your old int(temp) % 5 behavior)
        try:
            temp_f = float(int(temp_f) % bucket_mod)
        except Exception:
            temp_f = 0.0

    # Normalize rain
    raw = str(row['rain'].iloc[0]).strip().lower()
    rain_flag = 'rain' if raw in {'rain', '1', 'true', 'y', 'yes'} else 'no_rain'
    return temp_f, rain_flag


def print_date_type(date_input, df_weather, id_verona_card):
    giorni_festivi = holidays.Italy()
    row_weather = df_weather.loc[df_weather['date'] == date_input.strftime('%Y-%m-%d')]
    if not row_weather.empty:
        temperatura = row_weather['temp'].iloc[0]
        condizione = str(row_weather['rain'].iloc[0])
        if condizione == "nan": condizione = "sun"
    else:
        temperatura = None
        condizione = None
    if (date_input in giorni_festivi or date_input.weekday() == 6
        or date_input.weekday() == 5 or date_input == datetime(2022, 2, 14)):
    
        print(f"ID Verona Card: {id_verona_card}  Date of the visit: {date_input.strftime('%d-%m-%Y')} (public holiday)\t  Temperature°°: {temperatura}\t Weather: {condizione} ")
    else:
        print(f"ID Verona Card: {id_verona_card}  Date of the visit: {date_input.strftime('%d-%m-%Y')} (weekday)\t Temperature°: {temperatura}\t Weather: {condizione} ")


# Print stats about the itinerary
def print_stats(total_time_visit, total_time_distance, total_time_crowd, time_left, time_input, popular, poi_len, arp, gini, prefix=""):
    print(f"{prefix}Total time used: {total_time_visit} min")
    print(f"{prefix}Time walked: {total_time_distance} min")
    print(f"{prefix}Time in queue: {total_time_crowd} min")
    print(f"{prefix}Time left: {time_left} min")
    print(f"{prefix}Popular POI visited: {popular}")
    print(f"{prefix}ARP: {arp} ")
    print(f"{prefix}Gini: {gini} ")
    percentage_visit = total_time_visit * 100 / (time_input * 60)
    percentage_distance = total_time_distance * 100 / (time_input * 60)
    percentage_crowd = total_time_crowd * 100 / (time_input * 60)
    percentage_final = time_left * 100 / (time_input * 60)
    percentage_lost_time = percentage_distance + percentage_crowd + percentage_final
    print("{}Percentage of total time used (VT): {:3.2f}%".format(prefix, percentage_visit))
    print("{}Percentage of time walked     (MT): {:3.2f}%".format(prefix, percentage_distance))
    print("{}Percentage of time in queue   (QT): {:3.2f}%".format(prefix, percentage_crowd))
    print("{}Percentage of time left       (RT): {:3.2f}%".format(prefix, percentage_final))
    print("{}Percentage of time wasted         : {:3.2f}%".format(prefix, percentage_lost_time))
    print(f"{prefix} POI LEN = {poi_len}")



def arp_measure(poi_list, itinerary_list):
    arp = 0
    for poi in poi_list:
        cont = 0
        for itinerary in itinerary_list:
            if poi in itinerary:
                cont += 1
        arp += cont / len(itinerary_list)
    return arp / len(poi_list)

def gini_measure(poi_list, itinerary_list):
    gini = 0
    for p in poi_list:
        for q in poi_list:
            if p==q:
                continue
            cont_p = 0
            cont_q = 0
            for it in itinerary_list:
                if p in it:
                    cont_p += 1
                if q in it:
                    cont_q += 1
            diff = abs(cont_p - cont_q)
            gini += diff
    return gini / (len(poi_list) * len(poi_list) * len(itinerary_list))