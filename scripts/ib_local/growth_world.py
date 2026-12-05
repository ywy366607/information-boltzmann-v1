"""A small shared world that can be revisited, acted on, and opened outward."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Place:
    name: str
    arrival: str
    detail: str
    objects: tuple[str, ...]


PLACES = (
    Place('table', 'We are at the kitchen table. A cup and a bowl sit side by side.',
          'Look at the two rims. The bowl is wide and the cup is tall. Even the same water can look higher in the cup.',
          ('cup', 'bowl')),
    Place('sink', 'We are by the sink. The tap is here. We brought the cup and bowl.',
          'Look at the tap. Water runs down when the tap is open.',
          ('cup', 'bowl')),
    Place('garden', 'We are in the garden. A plant grows in a pot near the door. The cup and bowl are here too.',
          'The soil looks dry on top. Water can go down between the small pieces of soil and reach the roots.',
          ('cup', 'bowl', 'plant')),
)
_CONTAINERS = ('cup', 'bowl', 'bottle')
_SINKS = ('towel', 'plant')
_DIRECTIVE = re.compile(r'(?im)^[ \t]*@(act|offer):[ \t]*')
_POUR_RESULT = re.compile(
    rb'^(?:Mom pours|You pour) (water|milk) from the (cup|bowl|bottle) into the (cup|bowl|bottle)\.'
)


def caregiver_action(text):
    """Split a completed control line from speech; keep the world protocol out of the membrane."""
    marker = _DIRECTIVE.search(text)
    if marker is None:
        return text, '', ''
    command = text[marker.end():].strip()
    if not re.fullmatch(r'[a-zA-Z][a-zA-Z ]{0,95}', command):
        return text[:marker.start()].rstrip(), '', ''
    return text[:marker.start()].rstrip(), marker[1].lower(), command.lower()


class GrowthWorld:
    """One world, shared by reading and conversation. Prior and current views are separate events."""

    def __init__(self, state=None):
        saved = state or {}
        schema = saved.get('schema', 1)
        if schema not in (1, 2):
            raise ValueError('unknown growth world checkpoint')
        self.place = int(saved.get('place', 0))
        self.opened = int(saved.get('opened', 0))
        self.revision = int(saved.get('revision', 0))
        self.seen_revision = int(saved.get('seen_revision', -1))
        self.published_revision = int(saved.get('published_revision', -1))
        self.water = saved.get('water', 'cup')
        self.milk = saved.get('milk')
        self.wet_towel = bool(saved.get('wet_towel', self.water == 'towel'))
        self.towel_at = saved.get('towel_at', 'sink')
        self.watered_plant = bool(saved.get('watered_plant', self.water == 'plant'))
        self.focused = bool(saved.get('focused', False))
        # The old single greeting was for the table. New places retain their own history.
        legacy_welcome = [0] if schema == 2 and saved.get('welcomed') else []
        self.welcomed_places = set(saved.get('welcomed_places', legacy_welcome))
        self.gesture_demonstration = saved.get('gesture_demonstration')
        self.gesture_witnessed = bool(saved.get('gesture_witnessed', False))
        if not (0 <= self.place <= self.opened < len(PLACES)
                and self.water in (*_CONTAINERS, *_SINKS)
                and self.milk in (None, *_CONTAINERS) and self.milk != self.water
                and self.towel_at in ('table', 'sink')
                and self.welcomed_places.issubset(range(self.opened + 1))):
            raise ValueError('invalid growth world checkpoint')

    def state_dict(self):
        return dict(schema=2, place=self.place, opened=self.opened, revision=self.revision,
                    seen_revision=self.seen_revision, published_revision=self.published_revision,
                    water=self.water, milk=self.milk, wet_towel=self.wet_towel, towel_at=self.towel_at,
                    watered_plant=self.watered_plant, focused=self.focused,
                    welcomed_places=sorted(self.welcomed_places),
                    gesture_demonstration=self.gesture_demonstration,
                    gesture_witnessed=self.gesture_witnessed)

    @property
    def here(self):
        return PLACES[self.place]

    @property
    def objects(self):
        objects = self.here.objects
        if self.milk is not None:
            objects += ('bottle',)
        if self.here.name == self.towel_at:
            objects += ('towel',)
        return objects

    def situation(self):
        """Physical facts held fixed while an asynchronous participant prepares an act."""
        return self.place, self.water, self.milk, self.wet_towel, self.watered_plant, self.towel_at

    def matches_situation(self, saved):
        if saved is None:
            return False
        current = self.situation()
        recorded = tuple(saved)
        if len(recorded) == len(current) - 1:
            recorded += ('sink',)  # In older rooms the towel lived by the sink.
        return recorded == current

    def _neighbors(self):
        return tuple(i for i in (self.place - 1, self.place + 1) if 0 <= i < len(PLACES))

    def _observation(self):
        contents = {self.water: 'water', self.milk: 'milk'}
        facts = [f'There is {contents[part]} in the {part}.' if part in contents
                 else f'The {part} is empty.' for part in self.objects if part in _CONTAINERS]
        if 'towel' in self.objects:
            facts.append('The towel is wet where the water soaked in.' if self.wet_towel
                         else 'The towel is dry.')
        if 'plant' in self.objects:
            facts.append('The soil in the pot is dark and wet.' if self.watered_plant
                         else 'The soil in the pot is dry.')
        return ' '.join(facts)

    def _page(self, kind, lead='', *, exit_place=None):
        parts = [lead]
        if kind != 'changed':
            parts.append(self.here.detail if self.focused else self.here.arrival)
        parts.append(self._observation())
        if exit_place is not None:
            parts.append(f'This way leads to the {PLACES[exit_place].name}. We can go there or stay here.')
        elif kind == 'arrival':
            parts.append('You can look closer, point back to a page, or ask to move the water.')
            destinations = ' or '.join(f'the {PLACES[i].name}' for i in self._neighbors())
            parts.append(f'From here we can go to {destinations}.')
        raw = (' '.join(part for part in parts if part) + '\n').encode('utf-8')
        self.published_revision = self.revision
        return raw, b'', dict(source='text', growth_place=self.place, growth_revision=self.revision,
                              growth_kind=kind, growth_exit=exit_place)

    def ambient(self):
        if self.published_revision == self.revision:
            return b'', b'', {}
        return self._page('arrival')

    def observe(self, event, observation):
        """A complete view is known only after its bytes cross the membrane."""
        meta = event.metadata
        if observation.observer_id != 'mengli' or observation.payload_end != len(event.payload_bytes):
            return
        if event.event_id == self.gesture_demonstration:
            self.gesture_witnessed = True
        if meta.get('growth_place') == self.place and meta.get('growth_revision') == self.revision:
            self.seen_revision = self.revision

    def _change(self, *, focus=False):
        self.revision += 1
        self.focused = focus

    def available_actions(self):
        actions = []
        if self.water in _CONTAINERS:
            targets = [part for part in self.objects if part not in (self.water, self.milk)]
            actions.extend(f'pour water into {part}' for part in targets)
        elif self.here.name == 'sink' and self.milk != 'cup':
            actions.append('fill the cup')
        if self.milk is not None:
            actions.extend(f'pour milk into {part}' for part in self.objects
                           if part in _CONTAINERS and part not in (self.milk, self.water))
        elif self.here.name == 'table':
            actions.append('bring milk')
        if self.here.name in ('table', 'sink') and self.here.name != self.towel_at:
            actions.append('bring towel')
        actions.extend(f'go to the {PLACES[i].name}' for i in self._neighbors())
        return actions

    def caregiver_context(self):
        guidance = (
            'She has seen an action follow her pointing. Let her lead with a point or a word. '
            if self.gesture_witnessed else
            'A point to an actual earlier change can be a request to see it again. When the objects fit, '
            'show it directly and name what visibly changed. A familiar single word can also guide you. '
            'When she returns to a picture of the current state, show a small change with one of those objects. '
        )
        if self.gesture_witnessed and self.here.name == 'table' and self.towel_at == 'sink':
            guidance += ('At a pause, bring the towel over with @act: bring towel. She can stay at the table '
                         'and find a new place for water to go. Show her the towel before changing it. ')
        if 'towel' in self.objects:
            guidance += ('The cup and the towel can both receive water. If she points to either in the shared scene, '
                         'follow that interest and make a small fitting change. Let her see where the water went. ')
            if self.seen_revision == self.revision and not self.wet_towel and self.water in _CONTAINERS:
                guidance += (f'She has seen the dry towel next to the {self.water}. At the next natural pause, '
                             f'show how the cloth changes when it takes water from the {self.water}. '
                             'You can show it directly with @act: pour water into towel, then let her look. ')
        return (f'The shared world is at the {self.here.name}. {self._observation()} '
                'Follow what she says or points to. Use short familiar words. You can actually do one thing '
                'with a final line @act: COMMAND. ' + guidance +
                'If you ask whether she wants an action, use a final line '
                '@offer: COMMAND to leave the decision with her. She can accept the offer by pointing to its page. '
                'Choose the exact command from the moves possible here and now: '
                + '; '.join(self.available_actions()) + '. '
                'Say what you see now and let the world show the result before explaining it. '
                'If she wants to see something again, you can reverse a pour or return together. '
                'Bring in a new object or lead her to a nearby place when it fits what you are doing together.')

    def caregiver_opening(self):
        if self.place == 0:
            return 'Show one real action with the water now. Let her see the result before taking the next step.'
        return 'You have arrived somewhere new together. Draw her attention to one new object and see what she does.'

    def repeat_pour(self, event):
        """Map a recorded pour onto today's vessels, without resetting the scene."""
        meta = event.metadata
        if (event.producer_id != 'book' or meta.get('growth_kind') != 'changed'
                or meta.get('growth_place') != self.place or not meta.get('growth_action_id')):
            return None
        # The lead is generated by _pour, including in saved worlds without structured action data.
        match = _POUR_RESULT.match(event.payload_bytes)
        if match is None:
            return None
        liquid, before, after = (part.decode('ascii') for part in match.groups())
        current = self.water if liquid == 'water' else self.milk
        if current not in (before, after):
            return None
        target = after if current == before else before
        command = f'pour {liquid} into {target}'
        return command if command in self.available_actions() else None

    def offer(self, command):
        if command not in self.available_actions():
            return b'', b'', {}
        body, continuation, info = self._page(
            'offer', f'Mom is ready to {command}. Point to this page to say yes, or keep looking.')
        return body, continuation, dict(info, growth_offer=command, growth_actor='mother',
                                        growth_offer_state=list(self.situation()))

    def contact(self, text, *, operation=None, references=(), actor='mengli'):
        """Resolve the same physical action for a learner or a caregiver."""
        if operation is None:
            return self._page('offered')
        words = text.lower().strip().rstrip('.!?').split()
        phrase = ' '.join(words)
        known = [(ref, event) for ref, event in references
                 if ref.payload_start == 0 and ref.payload_end == len(event.payload_bytes)
                 and event.metadata.get('growth_place') == self.place]
        point = operation == 'point'
        if point:
            destination = next((event.metadata['growth_exit'] for _, event in known
                                if event.metadata.get('growth_exit') is not None), None)
        else:
            destination = next((i for i, place in enumerate(PLACES)
                                if re.fullmatch(rf'(?:(?:go back to|go to|back to|visit) )?(?:the )?{place.name}',
                                                phrase)), None)
        who = 'Mom' if actor == 'mother' else 'You'
        if destination is not None and destination != self.place:
            if destination not in self._neighbors():
                return self._page('look', 'We can go one place at a time.')
            self.place = destination
            self.opened = max(self.opened, destination)
            self._change()
            return self._page('arrival', f'{who} go{"es" if actor == "mother" else ""} to the {self.here.name}.')
        if not point:
            refill = (self.here.name == 'sink' and self.water in _SINKS and self.milk != 'cup'
                      and bool(re.fullmatch(r'(?:please )?fill (?:the )?cup(?: with water)?', phrase)))
            if refill:
                self.water = 'cup'
                self._change(focus=True)
                return self._page('changed', f'{who} fill{"s" if actor == "mother" else ""} the cup at the tap.')
            if phrase == 'bring milk' and self.milk is None and self.here.name == 'table':
                self.milk = 'bottle'
                self._change(focus=True)
                return self._page('changed', f'{who} bring{"s" if actor == "mother" else ""} a bottle of milk.')
            if (phrase == 'bring towel' and self.here.name in ('table', 'sink')
                    and self.here.name != self.towel_at):
                self.towel_at = self.here.name
                self._change(focus=True)
                return self._page('changed', f'{who} bring{"s" if actor == "mother" else ""} the towel over.')
            target = re.fullmatch(
                r'(?:please )?(?:pour|move|put) (?:the )?(water|milk) '
                r'(?:into|in|onto|on) (?:the )?(cup|bowl|bottle|towel|plant)',
                phrase,
            )
            if target:
                liquid, into = target.groups()
                return self._pour(liquid, into, who)
        if phrase in ('door', 'look at the door', 'where next') and self._neighbors():
            return self._page('door', exit_place=self._neighbors()[-1])
        looking = bool(known) if point else (
            phrase in ('look', 'look closer', 'water', 'where is the water', 'look again')
            or any(phrase in (part, f'look at the {part}') for part in self.objects))
        if looking and not self.focused:
            self._change(focus=True)
            return self._page('detail')
        return self._page('look') if looking else (b'', b'', {})

    def _pour(self, liquid, into, who):
        start = self.water if liquid == 'water' else self.milk
        other = self.milk if liquid == 'water' else self.water
        if into == start:
            return self._page('look', f'The {liquid} is already there.')
        if (start not in _CONTAINERS or into not in self.objects or into == other
                or (liquid == 'milk' and into not in _CONTAINERS)):
            return self._page('look', f'There is no way to pour the {liquid} there just now.')
        if liquid == 'water':
            self.water = into
            self.wet_towel |= into == 'towel'
            self.watered_plant |= into == 'plant'
        else:
            self.milk = into
        self._change(focus=True)
        prep = 'onto' if into in _SINKS else 'into'
        verb = 'pours' if who == 'Mom' else 'pour'
        return self._page('changed', f'{who} {verb} {liquid} from the {start} {prep} the {into}.')
