"""
Monkey : souris virtuelles pour tester une expérience micecraft sur le vrai matériel
==================================================================================

Principe
--------
Une instance de Monkey est une souris virtuelle avec un RFID et un poids. Elle
se déplace entre trois zones :

    HOUSE (zone de vie) <-porte côté maison-> SAS (gate) <-porte côté test-> TEST

et, dans chaque zone, produit ce qu'une vraie souris produirait sur le
matériel branché :

    SAS  : son poids sur la balance (gate.forcedWeightValue) et la lecture de
           sa puce quand l'antenne de la gate est active (AntennaRFID)
    TEST : des touches sur l'écran ("symbol xy touched ..." ou "missed ...")
           et des visites à la pompe ("animal in" puis "animal out")

Les lignes sont injectées dans le comListener de chaque appareil, c'est-à-dire
exactement là où arrive une ligne lue sur le port série. Ce sont donc les vrais
parseurs, la vraie logique de la gate et la vraie expérience qui réagissent.
On n'utilise pas comManager.addReceivedString : son tampon readBuffer est
partagé sans verrou avec le thread qui lit le port réel, et une injection
concurrente pourrait couper une ligne.

Les listeners de l'expérience s'exécutent de façon synchrone dans le thread du
Monkey, comme ils s'exécuteraient dans le thread du ComManager. Une exception
levée par l'expérience est donc attrapée ici et signalée comme violation.

Perception et décisions
-----------------------
Une souris ne décide qu'à partir de ce qu'elle peut percevoir :
    - état des portes : door.status et door.cacheOpenPercentage (mis à jour par
      la gate toutes les 250 ms ; on n'interroge jamais les moteurs, pour ne
      pas charger le bus Dynamixel)
    - images affichées : ts.getCurrentImageList()
    - pompe : wp.isLightOn(), et la goutte (wp.rewardDelivered et pas
      wp.rewardPicked)
Les états internes de l'expérience (room.state, room.animal_in, animal.phase,
animal.trials_dic...) ne servent qu'aux vérifications, jamais aux décisions.
Sinon le test serait circulaire.

Apprentissage
-------------
Chaque souris garde une valeur par image (identifiant d'image, pas son nom),
mise à jour quand elle perçoit le résultat de sa touche (règle de
Rescorla-Wagner) :
    lumière de la pompe allumée juste après la touche -> V += alpha * (1 - V)
    rien pendant FEEDBACK_WINDOW_S                    -> V += alpha * (0 - V)
Le choix entre les images affichées suit une loi softmax de température
`temperature`, avec un biais de côté `side_bias`. Un profil "learner" finit
donc par réussir les critères de phase, reversal compris, sans jamais lire la
phase.

Registre Monkey.ALL
-------------------
Comme Room.ALL dans l'expérience, Monkey.ALL est une liste de classe qui
contient toutes les souris virtuelles créées. Un seul thread de classe, lancé
par Monkey.start_all(), fait avancer toutes les souris toutes les TICK_S
secondes, dans l'ordre de création. Le registre sert à ce qu'une souris seule
ne peut pas savoir :
    - le poids total sur la balance d'une gate (somme des souris dans le sas)
    - les invariants qui concernent plusieurs souris (une seule en zone test)
    - la reproductibilité (une graine, un ordre de pas fixe)

Limites avec le matériel réel
-----------------------------
- Les moteurs et les lidars sont réels et ne voient pas la souris virtuelle.
  Une porte peut se fermer pendant qu'un Monkey la traverse : le Monkey recule
  alors dans la zone d'où il venait (événement "crossing_aborted" dans le log).
- La balance réelle continue d'envoyer ses mesures ; gate.forcedWeightValue
  remplace chacune d'elles par le poids total des Monkeys présents dans le sas.
  Monkey.stop_all() le remet à None. Ne pas utiliser en même temps les menus
  "Force weight" de l'interface.
- Une vraie goutte est délivrée par la pompe et n'est jamais bue : elle est
  évacuée par les flush de l'expérience.
- Les RFID des Monkeys sont enregistrés comme animaux par l'expérience : lancer
  les tests sous un nom d'expérience dédié pour ne pas polluer les données.

Utilisation (main_debug.py)
---------------------------
    from micecraft.devices.Monkey.Monkey import Monkey, NoTouchMonkey
    ...
    experiment = VisualDiscriminationExperiment(*experiment_parameters)
    ...
    Monkey("999000000001", profile="learner")
    Monkey("999000000002", profile="random", house_mean_s=60)
    NoTouchMonkey("999000000003", trials_per_session=5)
    Monkey.start_all(experiment, seed=1)
    app.aboutToQuit.connect(Monkey.stop_all)

Sous-classes
------------
Une sous-classe de Monkey change un comportement en redéfinissant une des
méthodes prévues pour ça :
    _should_leave(t, room)      quand quitter la zone test
    _on_session_start(t, room)  à l'entrée dans la zone test
Elle est enregistrée dans Monkey.ALL comme les autres et démarrée par
Monkey.start_all(). Exemple : NoTouchMonkey, en fin de fichier.

Dans le log, chercher :
    [monkey]                 actions et déplacements des souris virtuelles
    [monkey_scale]           poids imposé à la balance
    [monkey_violation]       invariant non respecté (début)
    [monkey_violation_end]   fin d'une situation anormale qui durait
    [monkey_error]           erreur interne du Monkey lui-même
    [monkey_report]          bilan, écrit par Monkey.stop_all()
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
import traceback
from typing import Any

from micecraft.soft.device_event.DeviceEvent import DeviceEvent


# ================ CONSTANTES ================

TICK_S = 0.1
"""Pas de temps du thread des Monkeys, en secondes."""

CROSSING_S = 0.6
"""Durée de passage sous une porte."""

DOOR_PASSABLE_PERCENT = 80
"""Ouverture minimale (en %) pour qu'une souris s'engage sous une porte."""

MAX_IN_SAS = 2
"""Nombre maximal de souris qui tiennent ensemble dans le sas."""

FEEDBACK_WINDOW_S = 2.0
"""Délai après une touche au-delà duquel, sans lumière, la souris conclut à
un échec."""

SCREEN_SIZE_PX = (1920, 1080)
"""Taille d'écran utilisée pour remplir les champs px des messages. Ces champs
ne sont que loggés par l'expérience : seuls les ratios et les noms comptent."""

# zones
HOUSE = "HOUSE"
CROSSING = "CROSSING"
SAS = "SAS"
TEST = "TEST"

# directions
TO_TEST = "TO_TEST"
TO_HOUSE = "TO_HOUSE"

# activités en zone test
SCREEN = "SCREEN"
PUMP = "PUMP"
EXPLORE = "EXPLORE"


# ================ PROFILS ================

_LEARNER: dict[str, Any] = dict(
    weight=None,  # g ; None = gate.mouseAverageWeight de la première room
    house_mean_s=20.0,  # attente moyenne dans la maison quand la porte est ouverte
    session_mean_s=120.0,  # durée moyenne souhaitée d'une session en zone test
    satiety_rewards=None,  # quitte la zone test après N gouttes (None = jamais)
    p_read=0.3,  # proba de lecture de la puce par pas, antenne active
    reaction_s=(0.5, 2.0),  # délai avant de franchir une porte qui s'ouvre
    p_turn_back_per_s=0.05,  # dans le sas : proba par seconde de faire demi-tour,
    # multipliée par (1 + temps passé dans le sas / 10 s) : une souris qui attend
    # devant une porte fermée finit par repartir
    leave_open_sas_s=10.0,  # dans le sas : si la porte de devant reste fermée et que
    # celle par où elle est arrivée reste ouverte aussi longtemps, elle repart par
    # là (la gate attend un sas vide, ou l'a renvoyée)
    rest_after_session_s=0.0,  # temps minimum dans la maison au retour d'une session
    rest_after_turn_back_s=5.0,  # idem après un demi-tour "porte laissée ouverte" :
    # laisse à la gate le temps de voir le sas vide et de refermer
    crowding_factor=0.1,  # entrée dans un sas déjà occupé : taux multiplié par ce facteur
    screen_interest=3.0,  # poids relatif de l'activité "écran"
    pump_interest=0.5,  # poids relatif de l'activité "pompe"
    explore_interest=1.0,  # poids relatif de l'activité "exploration"
    light_attraction=6.0,  # bonus de l'activité "pompe" quand la lumière est allumée
    p_miss=0.05,  # proba qu'une touche tombe à côté des images
    p_touch_blank=0.2,  # proba de toucher un écran vide lors d'une visite à l'écran
    alpha=0.2,  # vitesse d'apprentissage (0 = n'apprend pas)
    temperature=0.15,  # faible : exploite ce qu'elle a appris ; élevée : hasard
    side_bias=0.0,  # > 0 : préfère la gauche ; < 0 : la droite (unité : logit)
    lick_s=(1.0, 3.0),  # durée d'une visite à la pompe
    screen_approach_s=(1.0, 3.0),  # temps pour aller toucher l'écran
    explore_s=(2.0, 8.0),  # durée d'une phase d'exploration
    stuck_sas_s=90.0,  # au-delà : violation "stuck_in_sas"
    stuck_exit_s=120.0,  # au-delà : violation "cannot_leave_test"
)

PROFILES: dict[str, dict[str, Any]] = {
    # apprend l'association image -> récompense
    "learner": dict(_LEARNER),
    # touche au hasard, n'apprend jamais : reste bloquée sur les critères de
    # précision
    "random": {**_LEARNER, "alpha": 0.0},
    # apprend lentement et préfère nettement la gauche : teste la correction
    # de biais de côté si elle existe
    "biased_left": {**_LEARNER, "alpha": 0.05, "side_bias": 1.0},
    # peu motivée : peu de touches, boit rarement, sessions courtes
    "lazy": {
        **_LEARNER,
        "screen_interest": 0.5,
        "pump_interest": 0.1,
        "light_attraction": 0.5,
        "session_mean_s": 60.0,
    },
    # puce illisible : la gate doit la renvoyer dans la maison (EMPTYA)
    "bad_chip": {**_LEARNER, "p_read": 0.0},
    # trop lourde pour la fenêtre de +/- 30 % : la gate ne doit pas l'accepter
    "heavy": {**_LEARNER, "weight": 40.0},
    # comportement erratique : demi-tours, touches à côté, sessions très courtes
    "chaos": {
        **_LEARNER,
        "house_mean_s": 3.0,
        "session_mean_s": 30.0,
        "reaction_s": (0.1, 0.5),
        "p_turn_back_per_s": 0.3,
        "p_miss": 0.3,
        "p_touch_blank": 0.8,
        "pump_interest": 2.0,
    },
    # ne touche jamais l'écran : pour tester à la main en touchant soi-même.
    # Elle file vers la zone test dès que la porte de la maison s'ouvre (pas
    # d'attente, puce toujours lue, pas de demi-tour au hasard), y reste
    # longtemps, va boire quand la lumière s'allume (donc après une touche
    # réussie faite par l'expérimentateur), puis rentre dans la maison et s'y
    # repose 20 s, le temps que la gate termine sa sortie.
    # Pour qu'elle ne boive jamais non plus :
    # Monkey(..., profile="no_touch", pump_interest=0.0, light_attraction=0.0)
    "no_touch": {
        **_LEARNER,
        "house_mean_s": 0.5,
        "reaction_s": (0.1, 0.3),
        "p_read": 1.0,
        "p_turn_back_per_s": 0.0,
        "screen_interest": 0.0,
        "p_touch_blank": 0.0,
        "session_mean_s": 900.0,
        "stuck_exit_s": 300.0,
        "rest_after_session_s": 20.0,
    },
}


def _name(value: Any) -> str:
    """Nom d'une valeur d'Enum (DoorStatus, GateOrder...), sinon str()."""
    return getattr(value, "name", str(value))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


# ================ MONKEY ================


class Monkey:
    """Souris virtuelle. Voir la documentation du module."""

    ALL: list[Monkey] = []
    """Registre de toutes les souris virtuelles créées."""

    # état partagé par toutes les souris (géré par les méthodes de classe)
    _experiment: Any = None
    _rooms: list[Any] = []
    _thread: threading.Thread | None = None
    _running: bool = False
    _lock = threading.RLock()
    _t0: float = 0.0
    _since: dict[str, float] = {}
    _reported: set[str] = set()
    _violation_counts: dict[str, int] = {}
    _last_weight: dict[int, float] = {}
    _previous_excepthook: Any = None

    # ---------------- création ----------------

    def __init__(self, rfid: str, profile: str = "learner", **overrides: Any):
        """
        Parameters
        ----------
        rfid : str
            12 chiffres, comme une vraie puce (AntennaRFID n'accepte que ça).
            Un préfixe reconnaissable, par exemple "999", aide à repérer les
            souris virtuelles dans les données.
        profile : str
            Clé de PROFILES.
        **overrides
            Remplace un paramètre du profil, par exemple house_mean_s=60.
        """
        rfid = str(rfid)
        if len(rfid) != 12 or not rfid.isdigit():
            raise ValueError(f"RFID '{rfid}' : il faut exactement 12 chiffres.")
        if profile not in PROFILES:
            raise ValueError(
                f"Profil '{profile}' inconnu. Profils : {list(PROFILES)}"
            )
        params = dict(PROFILES[profile])
        unknown = set(overrides) - set(params)
        if unknown:
            raise ValueError(f"Paramètres inconnus : {sorted(unknown)}")
        params.update(overrides)

        self.rfid: str = rfid
        self.profile_name: str = profile
        self.p: dict[str, Any] = params
        self.weight: float | None = params["weight"]
        self.rng = random.Random(rfid)  # re-semé par start_all()

        # position
        self.zone: str = HOUSE
        self.room: Any = None
        """Room dont la souris occupe le sas ou la zone test (None : maison)."""
        self.heading: str = TO_TEST
        self.zone_since: float = 0.0
        self.crossing: dict[str, Any] | None = None
        self.reaction_deadline: float | None = None
        self.backward_open_since: float | None = None
        """Dans le sas : depuis quand la porte par où elle est arrivée est
        ouverte sans interruption."""
        self.rest_until: float = 0.0
        """Dans la maison : pas de nouvelle entrée dans un sas avant cet
        instant."""
        self.baseline: dict[str, Any] | None = None
        """Données de l'animal au démarrage (start_all), retirées dans le
        bilan : un animal rechargé d'une expérience précédente arrive avec son
        historique."""

        # session en zone test
        self.in_session: bool = False
        self.session_start: float = 0.0
        self.session_target_s: float = 0.0
        self.session_rewards: int = 0
        self.wants_to_leave: bool = False
        self.activity: str | None = None
        self.activity_end: float = 0.0
        self.pending_feedback: tuple[int, float] | None = None

        # apprentissage : identifiant d'image -> valeur dans [0, 1]
        self.values: dict[int, float] = {}

        # ce que la souris a réellement fait (vérité terrain)
        self.ledger: dict[str, int] = dict(
            sessions=0,
            rfid_reads=0,
            image_touches=0,
            missed_touches=0,
            perceived_success=0,
            perceived_fail=0,
            pump_visits=0,
            drops_found=0,
            crossings_aborted=0,
        )

        with Monkey._lock:
            if any(m.rfid == rfid for m in Monkey.ALL):
                raise ValueError(f"Un Monkey a déjà le RFID {rfid}.")
            Monkey.ALL.append(self)

    def __repr__(self) -> str:
        room = getattr(self.room, "name", None)
        return f"Monkey({self.rfid}, {self.profile_name}, {self.zone}, room={room})"

    # ---------------- démarrage et arrêt ----------------

    @classmethod
    def start_all(cls, experiment: Any, seed: int = 0, rooms: list | None = None):
        """Démarre le thread qui fait vivre toutes les souris de Monkey.ALL.

        Parameters
        ----------
        experiment : VisualDiscriminationExperiment
            Sert à trouver les rooms et, pour les vérifications seulement, les
            données des animaux (experiment.animals).
        seed : int
            Graine des tirages aléatoires. Même graine et mêmes souris : mêmes
            décisions, aux aléas du matériel près.
        rooms : list of Room, optional
            Par défaut toutes les rooms de l'expérience. La maison est commune
            à toutes les rooms.
        """
        # état commun à toutes les souris : toujours celui de Monkey, même si
        # la méthode est appelée depuis une sous-classe (NoTouchMonkey...)
        cls = Monkey
        with cls._lock:
            if cls._running:
                logging.info("[monkey] event: start_ignored reason: already_running")
                return
            if not cls.ALL:
                raise RuntimeError("Aucun Monkey créé avant start_all().")

            cls._experiment = experiment
            cls._rooms = list(rooms) if rooms is not None else list(
                experiment.get_all_rooms()
            )
            if not cls._rooms:
                raise RuntimeError("L'expérience n'a aucune room.")

            cls._t0 = time.monotonic()
            cls._since = {}
            cls._reported = set()
            cls._violation_counts = {}
            cls._last_weight = {}

            default_weight = float(cls._rooms[0].gate.mouseAverageWeight)
            for monkey in cls.ALL:
                monkey.rng = random.Random(f"{seed}-{monkey.rfid}")
                if monkey.weight is None:
                    monkey.weight = default_weight
                monkey.zone_since = 0.0
                monkey.rest_until = 0.0
                monkey.backward_open_since = None
                monkey.baseline = monkey._animal_counts()

            for room in cls._rooms:
                house_door, test_door = cls._doors(room)
                order = _name(room.gate.order)
                if order not in ("ONLY_ONE_ANIMAL_IN_A", "ONLY_ONE_ANIMAL_IN_B"):
                    logging.info(
                        f"[monkey] event: warning room: {room.name} "
                        f"gate_order: {order} info: maison supposée côté A"
                    )
                logging.info(
                    f"[monkey] event: room room: {room.name} gate_order: {order} "
                    f"house_door: {house_door.name} test_door: {test_door.name}"
                )
            for monkey in cls.ALL:
                logging.info(
                    f"[monkey] event: monkey rfid: {monkey.rfid} "
                    f"profile: {monkey.profile_name} weight_(g): {monkey.weight}"
                )
            logging.info(
                f"[monkey] event: start seed: {seed} monkeys: {len(cls.ALL)} "
                f"tick_(s): {TICK_S}"
            )

            cls._install_excepthook()
            cls._update_scales(force_log=True)
            cls._running = True
            cls._thread = threading.Thread(
                target=cls._loop, name="Monkey thread", daemon=True
            )
            cls._thread.start()

    @classmethod
    def stop_all(cls):
        """Arrête les souris, rend la balance réelle à la gate et écrit le
        bilan dans le log. Peut être branché sur app.aboutToQuit."""
        # état commun à toutes les souris : toujours celui de Monkey, même si
        # la méthode est appelée depuis une sous-classe (NoTouchMonkey...)
        cls = Monkey
        if not cls._running:
            return
        cls._running = False
        if cls._thread is not None and cls._thread is not threading.current_thread():
            cls._thread.join(timeout=2.0)

        with cls._lock:
            for monkey in cls.ALL:
                if monkey.activity == PUMP and monkey.room is not None:
                    monkey._inject(monkey.room.wp, "animal out")
                    monkey.activity = None
            for room in cls._rooms:
                try:
                    room.gate.disableForcedWeightValue()
                except Exception:
                    logging.info(
                        f"[monkey_error] room: {room.name} info: "
                        f"disableForcedWeightValue impossible"
                    )
            if cls._previous_excepthook is not None:
                threading.excepthook = cls._previous_excepthook
                cls._previous_excepthook = None
            cls.report()
            logging.info("[monkey] event: stop")

    @classmethod
    def _loop(cls):
        """Boucle du thread : un pas pour chaque souris, puis la balance et les
        invariants. Une erreur du Monkey lui-même est loggée sans arrêter la
        boucle."""
        next_tick = time.monotonic()
        while cls._running:
            try:
                with cls._lock:
                    t = cls._now()
                    for monkey in list(cls.ALL):
                        monkey._step(t)
                    cls._update_scales()
                    cls._check_invariants(t)
            except Exception:
                logging.error(
                    "[monkey_error] "
                    + traceback.format_exc().replace("\n", " | ")
                )
            next_tick += TICK_S
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()  # retard : on ne rattrape pas

    @classmethod
    def _now(cls) -> float:
        """Secondes depuis start_all()."""
        return time.monotonic() - cls._t0

    # ---------------- perception ----------------

    @staticmethod
    def _doors(room: Any) -> tuple[Any, Any]:
        """(porte côté maison, porte côté test) de la gate d'une room."""
        gate = room.gate
        if _name(gate.order) == "ONLY_ONE_ANIMAL_IN_A":
            return gate.doorB, gate.doorA
        return gate.doorA, gate.doorB

    @staticmethod
    def _passable(door: Any) -> bool:
        """Une souris peut-elle passer sous cette porte maintenant ?"""
        status = _name(door.status)
        if status in ("CLOSING", "CHECKING_CLOSE_LIDAR", "CLOSED"):
            return False
        return status == "OPENED" or door.cacheOpenPercentage >= DOOR_PASSABLE_PERCENT

    @staticmethod
    def _to_ratio(item: dict[str, Any]) -> tuple[float, float]:
        """Centre d'une image affichée, en ratio de l'écran."""
        x, y = float(item["centerX"]), float(item["centerY"])
        if item.get("unit") == "ratio":
            return x, y
        return x / SCREEN_SIZE_PX[0], y / SCREEN_SIZE_PX[1]

    @staticmethod
    def _px(xr: float, yr: float) -> tuple[int, int]:
        return int(xr * SCREEN_SIZE_PX[0]), int(yr * SCREEN_SIZE_PX[1])

    def _displayed_images(self, room: Any) -> list[dict[str, Any]]:
        """Images que la souris voit sur l'écran."""
        images = []
        for item in list(room.ts.getCurrentImageList()):
            if item.get("type") != "xy_image":
                continue
            xr, yr = self._to_ratio(item)
            images.append(dict(name=item["name"], id=int(item["id"]), xr=xr, yr=yr))
        return images

    @staticmethod
    def _drop_present(wp: Any) -> bool:
        return bool(wp.rewardDelivered and not wp.rewardPicked)

    # ---------------- un pas de temps ----------------

    def _step(self, t: float):
        if self.zone == HOUSE:
            self._step_house(t)
        elif self.zone == CROSSING:
            self._step_crossing(t)
        elif self.zone == SAS:
            self._step_sas(t)
        elif self.zone == TEST:
            self._step_test(t)

    def _step_house(self, t: float):
        """Dans la maison : entre dans un sas ouvert avec un taux constant,
        bien plus faible si le sas est déjà occupé, sauf pendant le repos qui
        suit une session."""
        if t < self.rest_until:
            return
        base_rate = TICK_S / max(self.p["house_mean_s"], TICK_S)
        for room in Monkey._rooms:
            house_door, _ = self._doors(room)
            if not self._passable(house_door):
                continue
            occupants = Monkey._count_in(room, SAS)
            if occupants >= MAX_IN_SAS:
                continue
            rate = base_rate * (self.p["crowding_factor"] if occupants else 1.0)
            if self.rng.random() < rate:
                self._start_crossing(t, room, house_door, HOUSE, SAS)
                return

    def _step_crossing(self, t: float):
        """Sous une porte : recule si la porte se referme, sinon arrive."""
        c = self.crossing
        assert c is not None
        if not self._passable(c["door"]):
            self.ledger["crossings_aborted"] += 1
            self._log(
                f"event: crossing_aborted door: {c['door'].name} "
                f"door_status: {_name(c['door'].status)} "
                f"door_open_(%): {c['door'].cacheOpenPercentage:.0f} "
                f"back_to: {c['origin']}"
            )
            self._arrive(t, c["origin"], c["room"])
            return
        if t >= c["end"]:
            self._arrive(t, c["target"], c["room"])

    def _step_sas(self, t: float):
        """Dans le sas : se fait lire la puce, avance quand la porte devant
        s'ouvre, fait parfois demi-tour."""
        room = self.room
        antenna = room.gate.antennaRFID
        if (
            antenna is not None
            and getattr(antenna, "enabled", False)
            and self.rng.random() < self.p["p_read"]
        ):
            self.ledger["rfid_reads"] += 1
            self._inject(antenna, self.rfid)

        house_door, test_door = self._doors(room)
        if self.heading == TO_TEST:
            forward, forward_zone = test_door, TEST
            backward, backward_zone = house_door, HOUSE
        else:
            forward, forward_zone = house_door, HOUSE
            backward, backward_zone = test_door, TEST

        if self._go_through(t, forward):
            self._start_crossing(t, room, forward, SAS, forward_zone)
            return

        if not self._passable(backward):
            self.backward_open_since = None
            return
        if self.backward_open_since is None:
            self.backward_open_since = t

        # la porte de derrière reste ouverte et celle de devant fermée : la gate
        # attend que le sas se vide (ou a refusé la souris), elle repart
        if (
            not self._passable(forward)
            and t - self.backward_open_since >= self.p["leave_open_sas_s"]
        ):
            self._log(
                f"event: turn_back toward: {backward_zone} reason: door_left_open "
                f"open_(s): {t - self.backward_open_since:.1f}"
            )
            self._start_crossing(t, room, backward, SAS, backward_zone)
            if backward_zone == HOUSE:
                self.rest_until = t + CROSSING_S + self.p["rest_after_turn_back_s"]
            return

        waited = t - self.zone_since
        rate = self.p["p_turn_back_per_s"] * (1.0 + waited / 10.0)
        if self.rng.random() < rate * TICK_S:
            self._log(f"event: turn_back toward: {backward_zone} reason: random")
            self._start_crossing(t, room, backward, SAS, backward_zone)

    def _step_test(self, t: float):
        """En zone test : enchaîne écran, pompe et exploration, puis repart
        vers le sas quand la session a assez duré."""
        room = self.room
        self._process_feedback(t, room)

        if not self.wants_to_leave and self._should_leave(t, room):
            self.wants_to_leave = True
            self._log(
                f"event: wants_to_leave session_(s): {t - self.session_start:.1f} "
                f"session_rewards: {self.session_rewards}"
            )

        if self.activity is not None and t < self.activity_end:
            return
        self._finish_activity(t, room)

        if self.wants_to_leave:
            _, test_door = self._doors(room)
            if self._go_through(t, test_door):
                self._start_crossing(t, room, test_door, TEST, SAS)
            return  # attend devant la porte

        self._start_activity(t, room)

    def _should_leave(self, t: float, room: Any) -> bool:
        """Vrai quand la souris décide de quitter la zone test : la session a
        assez duré, ou elle a bu assez de gouttes. Redéfinie par les
        sous-classes."""
        satiety = self.p["satiety_rewards"]
        return t - self.session_start >= self.session_target_s or (
            satiety is not None and self.session_rewards >= satiety
        )

    def _on_session_start(self, t: float, room: Any):
        """Appelée quand la souris entre dans la zone test pour une nouvelle
        session. Rien par défaut ; redéfinie par les sous-classes."""

    def _go_through(self, t: float, door: Any) -> bool:
        """Vrai quand la souris s'engage sous une porte ouverte, après son
        délai de réaction."""
        if not self._passable(door):
            self.reaction_deadline = None
            return False
        if self.reaction_deadline is None:
            self.reaction_deadline = t + self.rng.uniform(*self.p["reaction_s"])
            return False
        return t >= self.reaction_deadline

    # ---------------- déplacements ----------------

    def _start_crossing(self, t: float, room: Any, door: Any, origin: str, target: str):
        if origin == HOUSE:
            self.heading = TO_TEST
        elif origin == TEST:
            self.heading = TO_HOUSE
        self.crossing = dict(
            room=room, door=door, origin=origin, target=target, end=t + CROSSING_S
        )
        self.room = room
        self.zone = CROSSING
        self.reaction_deadline = None
        self._log(f"event: crossing from: {origin} to: {target} door: {door.name}")

    def _arrive(self, t: float, zone: str, room: Any):
        origin = self.crossing["origin"] if self.crossing else self.zone
        self.crossing = None
        self.reaction_deadline = None
        self.backward_open_since = None
        self.zone = zone
        self.zone_since = t
        self.room = None if zone == HOUSE else room
        self._log(f"event: move from: {origin} to: {zone}", room=room)

        if zone == HOUSE:
            if self.in_session and self.p["rest_after_session_s"] > 0:
                self.rest_until = t + self.p["rest_after_session_s"]
                self._log(f"event: rest duration_(s): {self.p['rest_after_session_s']:.1f}")
            self.in_session = False
            self.heading = TO_TEST
        elif zone == TEST:
            self.heading = TO_HOUSE
            if not self.in_session:
                self.in_session = True
                self.session_start = t
                self.session_target_s = self.rng.expovariate(
                    1.0 / max(self.p["session_mean_s"], TICK_S)
                )
                self.session_rewards = 0
                self.wants_to_leave = False
                self.activity = None
                self.ledger["sessions"] += 1
                self._log(f"event: session_start target_(s): {self.session_target_s:.1f}")
                self._on_session_start(t, room)

    # ---------------- activités en zone test ----------------

    def _start_activity(self, t: float, room: Any):
        light = room.wp.isLightOn()
        images = self._displayed_images(room)
        weights = [
            self.p["screen_interest"] * (1.0 if images else 0.2),
            self.p["pump_interest"] + (self.p["light_attraction"] if light else 0.0),
            self.p["explore_interest"],
        ]
        activity = self.rng.choices([SCREEN, PUMP, EXPLORE], weights=weights)[0]
        if activity == SCREEN:
            duration = self.rng.uniform(*self.p["screen_approach_s"])
        elif activity == PUMP:
            duration = self.rng.uniform(*self.p["lick_s"])
            self._pump_in(t, room)
        else:
            duration = self.rng.uniform(*self.p["explore_s"])
        self.activity = activity
        self.activity_end = t + duration

    def _finish_activity(self, t: float, room: Any):
        if self.activity == SCREEN:
            self._touch(t, room)
        elif self.activity == PUMP:
            self._inject(room.wp, "animal out")
            self._log("event: pump_out")
        self.activity = None

    def _choose_image(self, images: list[dict[str, Any]]) -> dict[str, Any]:
        """Softmax sur les valeurs apprises, plus le biais de côté."""
        temperature = max(float(self.p["temperature"]), 1e-3)
        logits = []
        for image in images:
            z = self.values.get(image["id"], 0.5) / temperature
            if image["xr"] < 0.5:
                z += self.p["side_bias"]
            logits.append(z)
        top = max(logits)
        weights = [math.exp(z - top) for z in logits]
        return self.rng.choices(images, weights=weights)[0]

    def _touch(self, t: float, room: Any):
        """Touche une image, à côté des images, ou un écran vide."""
        ts = room.ts
        images = self._displayed_images(room)

        # pour la vérification uniquement : un essai doit être compté si et
        # seulement si l'écran est actif, la room en TRIAL, et l'animal
        # enregistré dans la room est cette souris
        counted_expected = (
            bool(ts.enabled)
            and getattr(room, "state", None) == "TRIAL"
            and getattr(room.animal_in, "rfid", None) == self.rfid
        )
        before = self._animal_counts()

        if images and self.rng.random() >= self.p["p_miss"]:
            image = self._choose_image(images)
            xr = _clamp(image["xr"] + self.rng.gauss(0, 0.02), 0.0, 1.0)
            yr = _clamp(image["yr"] + self.rng.gauss(0, 0.02), 0.0, 1.0)
            icx, icy = self._px(image["xr"], image["yr"])
            tx, ty = self._px(xr, yr)
            line = (
                f"symbol xy touched {image['name']} id {image['id']} "
                f"at display_ratio: {xr:.3f},{yr:.3f} px: {icx},{icy},{tx},{ty}"
            )
            side = "left" if image["xr"] < 0.5 else "right"
            self._log(
                f"event: touch image: {image['name']} id: {image['id']} side: {side} "
                f"value: {self.values.get(image['id'], 0.5):.2f} "
                f"screen_enabled: {bool(ts.enabled)}"
            )
            self.ledger["image_touches"] += 1
            self.pending_feedback = (image["id"], t)
            ok = self._inject(ts, line)
            expected_delta = 1 if counted_expected else 0
            # la lumière s'allume tout de suite en cas de succès : la souris le
            # voit avant de choisir sa prochaine activité
            self._process_feedback(t, room)
        elif images or self.rng.random() < self.p["p_touch_blank"]:
            # bande du bas de l'écran : loin des images, centrées en y = 0.5
            xr = self.rng.uniform(0.05, 0.95)
            yr = self.rng.uniform(0.85, 0.95)
            tx, ty = self._px(xr, yr)
            line = f"missed display_ratio: {xr:.3f},{yr:.3f} px: {tx},{ty}"
            self._log(f"event: touch_missed images_displayed: {len(images)}")
            self.ledger["missed_touches"] += 1
            ok = self._inject(ts, line)
            expected_delta = 0
        else:
            return

        after = self._animal_counts()
        if ok and before is not None and after is not None:
            delta = after["trials"] - before["trials"]
            if delta != expected_delta:
                Monkey._violation_once(
                    "touch_count_mismatch",
                    f"rfid: {self.rfid} room: {room.name} line: '{line}' "
                    f"expected_new_trials: {expected_delta} new_trials: {delta} "
                    f"room_state: {getattr(room, 'state', None)} "
                    f"screen_enabled: {bool(ts.enabled)} "
                    f"animal_in: {getattr(room.animal_in, 'rfid', None)}",
                )

    def _pump_in(self, t: float, room: Any):
        """Met la tête dans la pompe ; boit la goutte s'il y en a une."""
        wp = room.wp
        drop = self._drop_present(wp)
        counted_expected = getattr(room.animal_in, "rfid", None) == self.rfid
        before = self._animal_counts()

        self.ledger["pump_visits"] += 1
        if drop:
            self.ledger["drops_found"] += 1
            self.session_rewards += 1
            if self.pending_feedback is not None:
                # trouver une goutte confirme que la dernière touche a réussi
                self._credit(reward=True)
        self._log(f"event: pump_in drop: {drop} light: {wp.isLightOn()}")
        ok = self._inject(wp, "animal in")

        after = self._animal_counts()
        if ok and counted_expected and before is not None and after is not None:
            delta = after["rewards"] - before["rewards"]
            expected = 1 if drop else 0
            if delta != expected:
                Monkey._violation_once(
                    "reward_count_mismatch",
                    f"rfid: {self.rfid} room: {room.name} drop_present: {drop} "
                    f"expected_new_rewards: {expected} new_rewards: {delta}",
                )
            if drop and getattr(room, "state", None) != "TRIAL":
                Monkey._violation_once(
                    "no_trial_after_reward",
                    f"rfid: {self.rfid} room: {room.name} "
                    f"room_state: {getattr(room, 'state', None)}",
                )

    def _process_feedback(self, t: float, room: Any):
        """Apprend de ce qu'elle perçoit après une touche sur une image."""
        if self.pending_feedback is None:
            return
        _, t_touch = self.pending_feedback
        if room.wp.isLightOn():
            self._credit(reward=True)
            if self.activity is not None:
                self.activity_end = t  # interrompt l'activité, la pompe attire
        elif t - t_touch >= FEEDBACK_WINDOW_S:
            self._credit(reward=False)

    def _credit(self, reward: bool):
        """Règle de Rescorla-Wagner sur l'image de la dernière touche."""
        if self.pending_feedback is None:
            return
        image_id, _ = self.pending_feedback
        self.pending_feedback = None
        alpha = float(self.p["alpha"])
        value = self.values.get(image_id, 0.5)
        target = 1.0 if reward else 0.0
        self.values[image_id] = value + alpha * (target - value)
        self.ledger["perceived_success" if reward else "perceived_fail"] += 1
        self._log(
            f"event: feedback result: {'reward' if reward else 'nothing'} "
            f"image_id: {image_id} value: {self.values[image_id]:.2f}"
        )

    # ---------------- injection dans les appareils ----------------

    def _inject(self, device: Any, line: str) -> bool:
        """Donne une ligne au comListener d'un appareil, comme si elle venait
        de son port série. Faux si l'expérience a levé une exception."""
        event = DeviceEvent(
            "ComManager",
            getattr(device, "comManager", None),
            line,
            data=getattr(device, "comPort", None),
        )
        try:
            device.comListener(event)
            return True
        except Exception:
            Monkey._violation_once(
                "listener_exception",
                f"rfid: {self.rfid} device: {getattr(device, 'name', device)} "
                f"line: '{line}' traceback: "
                + traceback.format_exc().replace("\n", " | "),
            )
            return False

    @classmethod
    def _update_scales(cls, force_log: bool = False):
        """Poids total des souris dans chaque sas. Une souris sous une porte
        du sas compte pour moitié."""
        for room in cls._rooms:
            gate = room.gate
            total = 0.0
            for monkey in cls.ALL:
                if monkey.room is not room:
                    continue
                if monkey.zone == SAS:
                    total += monkey.weight
                elif monkey.zone == CROSSING and SAS in (
                    monkey.crossing["origin"],
                    monkey.crossing["target"],
                ):
                    total += 0.5 * monkey.weight
            total = round(total, 2)

            if gate.arduino is None:
                # pas de balance branchée : personne n'appelle le listener
                gate.balanceLIDARListener(weight=total)
            else:
                # la vraie balance envoie ses mesures, la valeur forcée les
                # remplace (Gate.balanceLIDARListener)
                gate.forcedWeightValue = total

            if force_log or cls._last_weight.get(id(gate)) != total:
                cls._last_weight[id(gate)] = total
                logging.info(
                    f"[monkey_scale] room: {room.name} gate: {gate.name} "
                    f"total_weight_(g): {total}"
                )

    # ---------------- vérifications ----------------

    def _animal_counts(self) -> dict[str, Any] | None:
        """Ce que l'expérience a enregistré pour cette souris (vérification
        uniquement)."""
        animals = getattr(Monkey._experiment, "animals", None) or {}
        animal = animals.get(self.rfid)
        if animal is None:
            return None
        for _ in range(3):  # les dicts peuvent changer dans un autre thread
            try:
                trials = list(animal.trials_dic.values())
                rewards = list(animal.rewards_dic.values())
                return dict(
                    trials=len(trials),
                    success=sum(trials),
                    rewards=sum(rewards),
                    reward_searches=len(rewards),
                    phase=str(animal.phase),
                )
            except RuntimeError:
                time.sleep(0.001)
        return None

    @classmethod
    def _count(cls, key: str):
        base = key.split(":")[0]
        cls._violation_counts[base] = cls._violation_counts.get(base, 0) + 1

    @classmethod
    def _violation_once(cls, key: str, details: str):
        """Violation ponctuelle : loggée à chaque occurrence."""
        cls._count(key)
        logging.warning(f"[monkey_violation] key: {key} {details}")

    @classmethod
    def _flag(cls, t: float, key: str, condition: bool, grace_s: float, details: str):
        """Violation durable : loggée une fois quand la condition dure plus de
        grace_s secondes, puis une ligne [monkey_violation_end] quand elle
        cesse."""
        if condition:
            since = cls._since.setdefault(key, t)
            if key not in cls._reported and t - since >= grace_s:
                cls._reported.add(key)
                cls._count(key)
                logging.warning(
                    f"[monkey_violation] key: {key} duration_(s): {t - since:.1f} {details}"
                )
        elif key in cls._since:
            since = cls._since.pop(key)
            if key in cls._reported:
                cls._reported.discard(key)
                logging.info(
                    f"[monkey_violation_end] key: {key} duration_(s): {t - since:.1f}"
                )

    @classmethod
    def _count_in(cls, room: Any, zone: str) -> int:
        """Souris dans une zone d'une room, y compris celles qui y entrent."""
        n = 0
        for monkey in cls.ALL:
            if monkey.room is not room:
                continue
            if monkey.zone == zone:
                n += 1
            elif monkey.zone == CROSSING and monkey.crossing["target"] == zone:
                n += 1
        return n

    @classmethod
    def _check_invariants(cls, t: float):
        for room in cls._rooms:
            name = room.name
            gate = room.gate

            in_test = [m for m in cls.ALL if m.room is room and m.zone == TEST]
            cls._flag(
                t, f"several_in_test:{name}", len(in_test) > 1, 0.0,
                f"room: {name} rfids: {[m.rfid for m in in_test]}",
            )

            open_a = gate.doorA.cacheOpenPercentage
            open_b = gate.doorB.cacheOpenPercentage
            cls._flag(
                t, f"both_doors_open:{name}", open_a > 50 and open_b > 50, 1.0,
                f"room: {name} open_A_(%): {open_a:.0f} open_B_(%): {open_b:.0f}",
            )

            rfid_in = getattr(room.animal_in, "rfid", None)
            settled = [m for m in in_test if t - m.zone_since > 3.0]
            cls._flag(
                t, f"animal_in_mismatch:{name}",
                len(settled) == 1 and rfid_in != settled[0].rfid, 0.0,
                f"room: {name} monkey_in_test: "
                f"{settled[0].rfid if settled else None} experiment_animal_in: {rfid_in}",
            )

            present = any(m.room is room for m in cls.ALL)
            cls._flag(
                t, f"ghost_animal_in:{name}", rfid_in is not None and not present, 10.0,
                f"room: {name} experiment_animal_in: {rfid_in} info: aucune souris "
                f"dans le sas ni en zone test",
            )

            state = getattr(room, "state", None)
            cls._flag(
                t, f"fail_state_too_long:{name}", state == "FAIL", 15.0,
                f"room: {name} info: le TRIAL suivant devait revenir après 10 s",
            )
            cls._flag(
                t, f"trial_without_images:{name}",
                state == "TRIAL" and not room.ts.getCurrentImageList(), 2.0,
                f"room: {name}",
            )

            for attr in ("thread", "thread2"):
                thread = getattr(gate, attr, None)
                cls._flag(
                    t, f"gate_{attr}_dead:{name}",
                    thread is not None and not thread.is_alive() and not gate.stopped,
                    0.0, f"room: {name} gate: {gate.name}",
                )

        for m in cls.ALL:
            cls._flag(
                t, f"stuck_in_sas:{m.rfid}", m.zone == SAS, m.p["stuck_sas_s"],
                f"rfid: {m.rfid} room: {getattr(m.room, 'name', None)} heading: {m.heading}",
            )
            cls._flag(
                t, f"cannot_leave_test:{m.rfid}",
                m.zone == TEST and m.wants_to_leave, m.p["stuck_exit_s"],
                f"rfid: {m.rfid} room: {getattr(m.room, 'name', None)}",
            )

    @classmethod
    def _install_excepthook(cls):
        """Signale toute exception non attrapée dans un thread (gate,
        ComManager, Timer de l'expérience...), puis appelle le hook
        précédent."""
        # état commun à toutes les souris : toujours celui de Monkey, même si
        # la méthode est appelée depuis une sous-classe (NoTouchMonkey...)
        cls = Monkey
        if cls._previous_excepthook is not None:
            return
        previous = threading.excepthook

        def hook(args):
            tb = "".join(
                traceback.format_exception(
                    args.exc_type, args.exc_value, args.exc_traceback
                )
            )
            cls._violation_once(
                "thread_exception",
                f"thread: {getattr(args.thread, 'name', None)} "
                f"exception: {args.exc_type.__name__}: {args.exc_value} "
                f"traceback: " + tb.replace("\n", " | "),
            )
            previous(args)

        cls._previous_excepthook = previous
        threading.excepthook = hook

    # ---------------- bilan ----------------

    @classmethod
    def report(cls) -> list[dict[str, Any]]:
        """Écrit le bilan dans le log et le renvoie : ce que chaque souris a
        fait, à côté de ce que l'expérience a enregistré depuis start_all()
        (l'historique d'un animal rechargé n'est pas compté)."""
        rows = []
        for m in cls.ALL:
            row: dict[str, Any] = dict(
                rfid=m.rfid, profile=m.profile_name, zone=m.zone, **m.ledger
            )
            counts = m._animal_counts()
            if counts is not None:
                base = m.baseline or dict(trials=0, success=0, rewards=0)
                counts = dict(
                    counts,
                    trials=counts["trials"] - base["trials"],
                    success=counts["success"] - base["success"],
                    rewards=counts["rewards"] - base["rewards"],
                )
                row.update(
                    recorded_trials=counts["trials"],
                    recorded_success=counts["success"],
                    recorded_rewards=counts["rewards"],
                    phase=counts["phase"],
                )
                # écarts attendus faibles : une touche dont le résultat n'était
                # pas encore perçu, une touche pendant que l'écran était inactif
                row["diff_success"] = counts["success"] - m.ledger["perceived_success"]
                row["diff_rewards"] = counts["rewards"] - m.ledger["drops_found"]
            row["values"] = {k: round(v, 2) for k, v in sorted(m.values.items())}
            rows.append(row)
            logging.info(
                "[monkey_report] " + " ".join(f"{k}: {v}" for k, v in row.items())
            )
        logging.info(
            f"[monkey_report] violations: {dict(sorted(cls._violation_counts.items()))}"
        )
        return rows

    @classmethod
    def status(cls) -> str:
        """Résumé d'une ligne par souris, pratique dans une console."""
        with cls._lock:
            return "\n".join(
                f"{m.rfid} {m.profile_name:<12} {m.zone:<9} "
                f"room={getattr(m.room, 'name', None)} activity={m.activity} "
                f"sessions={m.ledger['sessions']} touches={m.ledger['image_touches']} "
                f"drops={m.ledger['drops_found']}"
                for m in cls.ALL
            )

    # ---------------- log ----------------

    def _log(self, message: str, room: Any = None):
        room = room if room is not None else self.room
        logging.info(
            f"[monkey] rfid: {self.rfid} zone: {self.zone} "
            f"room: {getattr(room, 'name', None)} t_(s): {Monkey._now():.1f} {message}"
        )


# ================ SOUS-CLASSES ================


class NoTouchMonkey(Monkey):
    """Souris qui ne touche jamais l'écran (profil "no_touch") et qui sort de
    la zone test tous les `trials_per_session` essais, puis y revient.

    Les touches sont faites à la main par l'expérimentateur. La souris compte
    les essais à partir de ce qu'elle perçoit, comme toutes les souris
    virtuelles (jamais à partir des données de l'expérience) :
        réussite : chaque goutte qu'elle boit pendant la session (une réussite
                   délivre exactement une goutte, et elle les boit toutes)
        échec    : les images disparaissent et l'écran reste vide au moins
                   BLANK_S secondes sans que la lumière de la pompe s'allume
    L'écran vide ne suffit pas pour les réussites : si elle est déjà près de
    la pompe, elle boit et l'essai suivant s'affiche en moins de 0,1 s, entre
    deux de ses regards.

    Après le dernier essai, si une goutte attend dans la pompe, elle la boit
    avant de partir. Elle se repose ensuite rest_after_session_s secondes dans
    la maison (20 s par défaut) et revient. Elle ne sort jamais sur une durée :
    tant que personne ne touche l'écran, elle reste dans la zone test.

    Exemple :
        NoTouchMonkey("999000000003", trials_per_session=5)
        NoTouchMonkey("999000000004", trials_per_session=3, rest_after_session_s=60)
    """

    BLANK_S = 0.5
    """Durée minimale d'écran vide, lumière éteinte, pour compter un échec.
    L'effacement qui précède l'affichage d'un nouvel essai ne dure que
    quelques ms ; après un échec, l'écran reste vide 10 s.
    La souris regarde l'écran tous les TICK_S (0,1 s) : un essai touché moins
    de 0,1 s après son affichage pourrait lui échapper, ce qui n'arrive pas
    avec une main humaine."""

    def __init__(self, rfid: str, trials_per_session: int = 5, **overrides: Any):
        """
        Parameters
        ----------
        rfid : str
            12 chiffres, comme pour Monkey.
        trials_per_session : int
            Nombre d'essais avant de ressortir de la zone test.
        **overrides
            Paramètres du profil "no_touch" à remplacer, par exemple
            rest_after_session_s=60.
        """
        if int(trials_per_session) < 1:
            raise ValueError("trials_per_session doit être au moins 1.")
        super().__init__(rfid, profile="no_touch", **overrides)
        self.profile_name = "no_touch_cycle"
        self.trials_per_session: int = int(trials_per_session)
        self.session_fails: int = 0
        """Échecs vus depuis l'entrée dans la zone test (les réussites sont
        les gouttes bues : self.session_rewards)."""
        self.images_seen: bool = False
        """Des images étaient à l'écran depuis le dernier écran vide."""
        self.blank_since: float | None = None
        """Depuis quand l'écran est vide, après des images."""
        self.blank_rewarded: bool = False
        """La lumière s'est allumée (ou une goutte attend) pendant cet écran
        vide : c'est une réussite, pas un échec."""
        self.logged_trials: int = 0

    @property
    def session_trials(self) -> int:
        """Essais vus depuis l'entrée dans la zone test."""
        return self.session_rewards + self.session_fails

    def _on_session_start(self, t: float, room: Any):
        self.session_fails = 0
        self.logged_trials = 0
        self.images_seen = bool(self._displayed_images(room))
        self.blank_since = None
        self.blank_rewarded = False

    def _watch_fails(self, t: float, room: Any):
        """Compte un échec quand les images disparaissent pour de bon sans
        que la lumière de la pompe s'allume."""
        if self._displayed_images(room):
            self.images_seen = True
            self.blank_since = None
            return
        if not self.images_seen:
            return
        if self.blank_since is None:
            self.blank_since = t
            self.blank_rewarded = False
        if room.wp.isLightOn() or self._drop_present(room.wp):
            self.blank_rewarded = True
        if t - self.blank_since >= NoTouchMonkey.BLANK_S:
            self.images_seen = False
            self.blank_since = None
            if not self.blank_rewarded:
                self.session_fails += 1

    def _should_leave(self, t: float, room: Any) -> bool:
        self._watch_fails(t, room)
        if self.session_trials != self.logged_trials:
            self.logged_trials = self.session_trials
            self._log(
                f"event: trial_seen session_trials: "
                f"{self.session_trials}/{self.trials_per_session} "
                f"success: {self.session_rewards} fail: {self.session_fails}"
            )
        return (
            self.session_trials >= self.trials_per_session
            and not self._drop_present(room.wp)
        )
