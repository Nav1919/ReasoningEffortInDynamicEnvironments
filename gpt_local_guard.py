"""Public-observation action guard for the Freeway game only."""
from observation_control import predicted_occupancy


def guard(observation, proposal):
    y=int(observation['state']['player_states'])
    occupancy=predicted_occupancy(observation)
    destinations={'U':min(9,y+1),'S':y,'D':max(0,y-1)}
    safe=[a for a in 'USD' if 0 not in occupancy.get(destinations[a],[])]
    if proposal in safe:
        return {'action':proposal,'reason':'proposal_safe','safe_estimate':safe,'overridden':False}
    action=safe[0] if safe else 'S'
    return {'action':action,'reason':'proposal_invalid' if proposal not in destinations else 'proposal_unsafe',
            'safe_estimate':safe,'overridden':action!=proposal}
