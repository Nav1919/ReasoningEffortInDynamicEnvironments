"""Lossless current-state decoding for the pinned Freeway observation encoding.

No simulator access, future rollouts, safety labels or action selection. Input:
public structured observation and optional past transition feedback. Output:
integer cells and timer countdowns. See test_freeway_observation.py.
"""
import copy
import json
import math
import numbers


def integer(value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value) or int(value)!=value:
        raise ValueError('Expected an exact finite integer in the observation')
    return int(value)


def decode(observation):
    cars=[]
    for row in observation['state']['car_states']:
        lane,encoded,direction,speed,length=row
        lane=integer(lane)
        if not 1<=lane<=8:raise ValueError('Unknown lane')
        if encoded is None:
            if any(v is not None for v in row[1:]):raise ValueError('Partial inactive car')
            continue
        encoded,speed,length=map(integer,(encoded,speed,length))
        if direction not in ('right','left') or (length+1)%12 or not 1<=(length+1)//12<=4:
            raise ValueError('Unsupported direction or length')
        sign=1 if direction=='right' else -1
        if speed in (3,4,6,12):
            period=12//speed
            head=math.floor(encoded/12) if sign==1 else math.ceil(encoded/12)
            phase=sign*(encoded-12*head)
            if phase%speed or not 0<=phase//speed<period:raise ValueError('Invalid timer phase')
            countdown=period-phase//speed
            distance=1
        elif speed in (24,36,48):
            if encoded%12:raise ValueError('Fast car head must be on an integer cell')
            head=encoded//12;distance=speed//12;period=countdown=1
        else:raise ValueError('Unsupported encoded speed')
        size=(length+1)//12
        cars.append({'lane_y':lane,'head_cell':head,'direction':direction,
            'cells_per_move':distance,'move_period_turns':period,'turns_until_move':countdown,
            'length_cells':size,'occupied_cells':[head-sign*i for i in range(size)]})
    return {'turn':integer(observation['game_turn']),
        'player_y':integer(observation['state']['player_states']),'cars':cars}


def prompt(observation,tick_seconds,feedback=(),local=False):
    snapshot=decode(observation)
    # A delayed view must never receive later transition feedback.
    past=[copy.deepcopy(row) for row in feedback if row['turn']<=snapshot['turn']][-8:]
    columns=('lane_y','head_cell','direction','cells_per_move','move_period_turns',
             'turns_until_move','length_cells','occupied_cells')
    table=' | '.join(columns)+'\n'+'\n'.join(
        ' | '.join(str(car[key]) for key in columns) for car in snapshot['cars'])
    if local:
        groups=[]
        for action,lane in [('U',min(9,snapshot['player_y']+1)),('S',snapshot['player_y']),('D',max(0,snapshot['player_y']-1))]:
            groups.append(action+' destination_y='+str(lane)+'; CURRENT cars only:\n'+
                ' | '.join(columns[1:])+'\n'+
                ('\n'.join(' | '.join(str(car[key]) for key in columns[1:])
                    for car in snapshot['cars'] if car['lane_y']==lane) or '(no cars)'))
        table='\n\n'.join(groups)
        table+=('\nSynthetic rule examples, unrelated to the current traffic: '
            'a single-cell right-moving car at head -1, step 1, countdown 1 moves to cell 0; '
            'a left-moving length-2 car at head 2, step 1, countdown 1 occupies [1,2] after moving. '
            'Compute each candidate using ONLY its own listed current cars. These examples are not current-state answers.')
    return (
        'Play Freeway. Choose U (player_y + 1), D (player_y - 1), or S (stay). '
        'Reach player_y=9 from 0 within 100 turns. The player is at horizontal cell 0. '
        'Board cells are integers from -4 to +4; lanes are y=1 through 8. '
        'All positions and lengths below are already decoded into INTEGER CELLS. '
        'Each car occupies head_cell and length_cells-1 cells behind it. '
        'A right-moving car extends left of its head; a left-moving car extends right. '
        'One turn: move the player first; reaching y=9 wins immediately. Otherwise update cars: '
        'a head below -4 teleports to +4, a head above +4 teleports to -4, with no extra move that turn. '
        'For an in-bounds head, decrease turns_until_move by 1. At zero, move the head by cells_per_move '
        'in its direction and reset the countdown to move_period_turns; otherwise the head stays put. '
        'Then check updated occupied cells: collision occurs when a car in the player lane occupies cell 0. '
        'Only updated cells count, not swept paths. A collision resets player_y to 0 and traffic to its '
        'seeded starting layout; elapsed turns and lost score remain. '
        'Score starts at 100 and decreases each turn. S can also collide in a traffic lane. '
        'Use the recent actual transitions to avoid repeating a collision/reset loop. '
        'Evaluate the candidate destination lanes after the car update; make progress when safe. '
        f'The world advances approximately every {tick_seconds} seconds and applies S while you think. '
        'These are snapshot facts, not a prediction of the state when your answer arrives. '
        'Return only U, D, or S.\n\nSnapshot: turn='+str(snapshot['turn'])+
        ', player_y='+str(snapshot['player_y'])+'\nCars (one row per car):\n'+table+
        '\nRecent actual transitions (past only):\n'+json.dumps(past))
