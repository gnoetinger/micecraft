'''
Created on 23 sept. 2021

@author: Fab
'''

# =============================================================================
# VUE D'ENSEMBLE DE Gate.py
# =============================================================================
#
# Une "gate" est un sas entre deux zones, A et B, fermé à chaque bout par une porte :
#
#     zone A  ==[ porte A ]==  couloir (balance + antenne RFID)  ==[ porte B ]==  zone B
#
# Matériel piloté :
#   - 2 portes (classe Door), chacune actionnée par un moteur Dynamixel AX-12 ;
#   - une balance qui pèse le contenu du couloir, lue par un Arduino (ArduinoReader) ;
#   - 4 capteurs LIDAR, 2 par porte, lus par le même Arduino ;
#   - une antenne RFID qui lit la puce des animaux (AntennaRFID).
#
# PRINCIPE CENTRAL : un petit langage de scénarios.
# Chaque scénario (GateOrder) est une liste d'instructions en texte, self.logicList,
# construite par setOrder(). self.logicCursor désigne l'instruction courante, et
# playLogic() l'exécute environ 10 fois par seconde.
#
# Instructions disponibles :
#   OPEN DOOR_x / CLOSE DOOR_x    ordonne le mouvement de la porte A ou B
#   WAIT DOOR_x                   attend que la porte ait fini son mouvement
#   WAIT SINGLE_ANIMAL            attend un poids correspondant à un seul animal
#   WAIT AT_LEAST_ONE_ANIMAL      attend un poids d'au moins un animal
#   WAIT 5s                       attend une durée donnée
#   CHECK_ONE_ANIMAL              confirme sur plusieurs mesures qu'il y a un seul animal
#   CHECK_NO_ANIMAL               confirme que le couloir est vide
#   CHECK_ANIMAL_ID_TOA / _TOB    lit le RFID et décide si l'animal peut aller vers A ou B
#   TARE BALANCE                  remet la balance à zéro
#   LOG texte                     écrit un log et émet un événement
#   GOTO LABEL                    saute à la ligne qui porte ce label
#   SETORDER NO_ORDER             arrête le scénario
#
# "LABEL: instruction" donne un nom à une ligne.
# "ERRORGOTO LABEL", à la fin d'un CHECK_..., indique où sauter si la vérification échoue.
#
# THREADS :
#   - monitor()   déroule le scénario (playLogic), un cycle toutes les 100 ms environ ;
#   - monitor2()  lance la sécurité des portes (Door.performLogic), au plus toutes les 250 ms ;
#   - le thread de lecture série de l'Arduino appelle balanceLIDARListener() ;
#   - le thread de lecture série de l'antenne appelle rfidDetectionListener().
#
# ÉVÉNEMENTS :
# La gate prévient l'extérieur avec des DeviceEvent (fireEvent). Une expérience s'y abonne
# avec addDeviceListener() et réagit souvent au texte de event.description (par exemple
# "WEIGHT OK" ou "allowed to cross"). Modifier un texte de log peut donc casser une expérience.
# =============================================================================

import time
import threading

from enum import Enum
    

import numpy as np
import inspect
from datetime import datetime
import logging

from inspect import getframeinfo, stack


import socket

import traceback

from micecraft.devices.gate.Parameters import MAX_GATE_WEIGHT_LIST_SIZE,\
    CLOSED_DOOR_POSITION_RAT, CLOSED_DOOR_POSITION_MOUSE,\
    OPENED_DOOR_POSITION_RAT, OPENED_DOOR_POSITION_MOUSE, NB_OBSERVATION_RFID,\
    DEFAULT_TORQUE_AND_SPEED_LIMIT_MOUSE, DEFAULT_TORQUE_LIMIT_RAT,\
    DEFAULT_SPEED_LIMIT_RAT, NB_VALUE_TO_COMPUTE_MEAN_WEIGHT,\
    NB_OBSERVATION_WEIGHT
from micecraft.devices.antenna_rfid.AntennaRFID import AntennaRFID
from micecraft.devices.gate.Door import Door
from micecraft.soft.device_event.DeviceEvent import DeviceEvent
from micecraft.devices.gate.dxl_control.MotorManager import MotorManager
from micecraft.devices.gate.dxl_control.Ax12Motor import Ax12Motor
from micecraft.devices.gate.arduino_reader.ArduinoReader import ArduinoReader

# Outil de debug : renvoie les noms de 3 fonctions appelantes. Il n'est appelé nulle part.
def getCaller():
    
    all_stack_frames = inspect.stack()
    answer = ""    
    answer += all_stack_frames[2][3] + " / "
    answer += all_stack_frames[3][3] + " / "
    answer += all_stack_frames[4][3] + " / "
    
    #for n in caller_stack_frame:
    #    print ( n )
    
    return answer

# Type d'animal. Change la course, la vitesse et le couple des portes (voir __init__).
class GateMode(Enum):
    MOUSE = 1
    RAT = 2
    
            
# Scénarios que la gate sait exécuter. On en lance un avec setOrder(), qui contient
# le détail de chacun.
#   NO_ORDER                       aucun scénario, la gate ne fait rien
#   ALLOW_SINGLE_A_TO_B / B_TO_A   fait passer les animaux un par un, dans un seul sens
#   ONLY_ONE_ANIMAL_IN_B / _IN_A   un seul animal à la fois dans la zone B (ou A) : la gate
#                                  le laisse entrer et attend son retour avant le suivant
#   ALLOW_MULTIPLE_A_TO_B / B_TO_A passage dans un sens, en groupe possible, sans RFID
#   EMPTY_IN_A / _IN_B             vide le couloir vers A ou B, puis s'arrête
#   OPEN_CLOSE_HABITUATION         ouvre et ferme les portes en boucle
#   TEST_RFID_GATE_MODE            lit les RFID en boucle, sans bouger les portes
class GateOrder(Enum):
    ALLOW_SINGLE_A_TO_B = 1
    ALLOW_SINGLE_B_TO_A = 2
    ONLY_ONE_ANIMAL_IN_B = 3
    ONLY_ONE_ANIMAL_IN_A = 11
    NO_ORDER = 4
    OPEN_CLOSE_HABITUATION = 5
    ALLOW_MULTIPLE_A_TO_B = 6
    ALLOW_MULTIPLE_B_TO_A = 7
    EMPTY_IN_A = 8
    EMPTY_IN_B = 9
    TEST_RFID_GATE_MODE = 10

# -----------------------------------------------------------------------------
# LES CLASSES *Logic : tâches qui durent plusieurs cycles
# -----------------------------------------------------------------------------
# playLogic() crée l'objet, appelle process() à chaque cycle et regarde deux drapeaux :
#   done = True    réussite, on passe à l'instruction suivante ;
#   error = True   échec, on saute au label ERRORGOTO (sans ERRORGOTO, on rejoue la ligne).
#
# WaitForSecondLogic : instruction "WAIT 5s", attend simplement la durée demandée.
# (Le commentaire sur la ligne "class" est un copier-coller, il ne s'applique pas ici.)
class WaitForSecondLogic(): # check if only 1 animal is present
    
    def __init__(self, gate , seconds ):
        self.done = False
        self.error = False
        self.seconds = float( seconds )
        '''
        self.observationTime = 6 # number of observation ( 1 observation = 1/10 of second )
        self.gate = gate
        self.weightList = []
        '''
        self.startTime = datetime.now()        
    
    def process(self):

        now  = datetime.now()
        diff = (now-self.startTime ).total_seconds()
        #print( "Waiting... " , diff )
        if diff > self.seconds:
            self.done = True                

# Instruction "CHECK_ONE_ANIMAL" : confirme qu'un seul animal est dans le couloir.
# Stocke le poids à chaque cycle. Après NB_OBSERVATION_WEIGHT + 1 cycles (5, soit 0,5 s
# environ), fait la moyenne des 4 dernières mesures. Si elle correspond à un animal, ce
# poids est retenu dans gate.lastAnimalWeight.
class CheckForOneAnimalLogic(): # check if only 1 animal is present
    
    def __init__(self, gate ):
        self.observationTime = NB_OBSERVATION_WEIGHT # number of observation
        self.done = False        
        self.error = False
        self.gate = gate
        self.weightList = []        
    
    def process(self):
                
        self.weightList.append( self.gate.getCurrentWeight() )        
        self.observationTime-=1
        #print( self.weightList )
        
        if self.observationTime < 0:
            mean = np.mean( self.weightList[-NB_VALUE_TO_COMPUTE_MEAN_WEIGHT:] )
            logging.info(f"CheckForOneAnimalLogic: Mean weight : {str(mean)}" )
            if self.gate.isWeightOfOneMouse( mean ):
                info = self.gate.name + " CheckForOneAnimalLogic WEIGHT OK: " + str( mean )
                logging.info( info )
                self.gate.setLastAnimalWeight( mean )
                self.gate.fireEvent( DeviceEvent( "gate", self.gate, info ) )
                self.done = True                
            else:
                info = self.gate.name + " CheckForOneAnimalLogic WEIGHT ERROR: " + str( mean ) 
                logging.info( info )
                self.gate.fireEvent( DeviceEvent( "gate", self.gate, info ) )
                self.error = True            

            
# Instruction "CHECK_NO_ANIMAL" : même principe que ci-dessus, mais réussit si le poids
# moyen est inférieur au quart du poids d'un animal (6,25 g pour un animal de 25 g).
class CheckNoAnimalLogic():
    
    def __init__(self, gate ):
        self.observationTime = NB_OBSERVATION_WEIGHT # number of observation ( 1 observation = 1/10 of second )
        self.done = False
        self.error = False
        self.gate = gate
        self.weightList = []        
    
    def process(self):
                
        self.weightList.append( self.gate.getCurrentWeight() )        
        self.observationTime-=1
        
        if self.observationTime < 0:
            mean = np.mean( self.weightList[-NB_VALUE_TO_COMPUTE_MEAN_WEIGHT:] )
            #logging.info(f"CheckNoAnimalLogic: Mean weight : {str(mean)}"  )        
            #print("CheckNoAnimalLogic: Mean weight : " , mean )            
            if mean < self.gate.mouseAverageWeight /4:
                self.done = True
                #logging.info(f"CheckNoAnimalLogic: Mean weight : Ok No animal."  )
            else:
                self.error = True
                #logging.info(f"CheckNoAnimalLogic: Mean weight : Animal is still present "  )
            
        
# Instruction "CHECK_ANIMAL_ID_TOA" ou "_TOB" : lit la puce de l'animal et décide s'il passe.
# sideText ("TO SIDE A" ou "TO SIDE B") donne la direction. Il est repris dans les messages,
# et Gate.listener() comme les expériences s'en servent.
# Durée maximale : NB_OBSERVATION_RFID + 1 cycles, soit environ 10 s.
# (Le commentaire sur la ligne "class" est un copier-coller, il ne s'applique pas ici.)
class CheckAnimalIdLogic(): # check if only 1 animal is present
    
    def __init__(self, gate, sideText ):
        self.maxNbObservationRFID = NB_OBSERVATION_RFID
        self.observationTime = self.maxNbObservationRFID # number of observation ( 1 observation = 1/10 of second )
        self.done = False
        self.error = False
        self.gate = gate
        self.sideText = sideText   
        self.lastProcessCall = datetime.now()
        self.startTime = datetime.now()
        
    def process(self):

        lastCall = ( datetime.now() - self.lastProcessCall ).total_seconds()
        self.lastProcessCall = datetime.now()
        
        dt = datetime.now()
        #logging.info( f"start CheckAnimalIdLogic (last call) {lastCall} s" );
        # Active l'antenne de la gate et demande à Live Mouse Tracker de suspendre ses propres
        # lectures RFID (vraisemblablement pour éviter des interférences entre antennes).
        if self.gate.rfidControlEnabled:
            self.gate.antennaRFID.enableReading( True )
            self.gate.LMT_RFIDStop()
        
        # Contrôle RFID désactivé : tout animal est accepté.
        if self.gate.rfidControlEnabled == False: # accept all
            print( f"RFIDCONTROL ENABLED: {self.gate.rfidControlEnabled}") 
            self.done = True
            self.error = False
            return
        
        self.observationTime-=1
        
        info = "[RFID CHECK]["+self.gate.name+"] Checking RFID: remaining attempts: " + str ( self.observationTime )
        logging.info( info );
        self.gate.fireEvent( DeviceEvent( "gate", self.gate, info ) )
        
        duration= (datetime.now()-dt).total_seconds()
        #logging.info( f"end CheckAnimalIdLogic {duration}" );
        
        #logging.info( "["+self.name + "] rfid list size: " + str( len( self.gate.RFIDDetectionList ) ) );
        
        # avoid spamming of RFID read        
        nbRFIDreading = len( self.gate.RFIDDetectionList ) 
        '''
        if nbRFIDreading > 0:
            logging.info( f"nb rfid read received: {nbRFIDreading}")
        '''
        # Retire les doublons, puis vide la liste partagée. rfidDetectionListener() y ajoute sans
        # verrou : une lecture arrivant entre ces deux lignes serait perdue, mais l'antenne continue
        # de lire aux cycles suivants.
        rfidDetectedListUnSpammed = list(set( self.gate.RFIDDetectionList )) # remove all doublons
        
        self.gate.RFIDDetectionList.clear()
        
        # ATTENTION : chaque cas se termine par un return, donc seul le premier RFID est traité.
        # L'ordre d'un set étant arbitraire, si deux puces sont lues, on ne sait pas laquelle décide.
        # C'est le contrôle du poids, fait avant, qui écarte normalement le cas de deux animaux.
        for rfid in rfidDetectedListUnSpammed:
            #self.gate.RFIDDetectionList.remove(rfid)
            logging.info("parsing rFIDs..")
            duration = ( datetime.now() - self.startTime ).total_seconds()
            info = f"[RFID CHECK][{self.gate.name}] RFID {rfid} read in: {self.maxNbObservationRFID-self.observationTime} / {self.maxNbObservationRFID} time: {duration:.2f} seconds side: {self.sideText}"
            logging.info( info )   
            
            '''
            if self.gate.gateRFIDCheckCallBack != None:
                auth = self.gate.gateRFIDCheckCallBack( rfid, self.sideText )
                
                # fixme: with the callback, bypass all list and accept the RFID.
                # at the moment the callback only works for animal not allowed
                if auth == False:
                    info = f"[RFID CHECK][{self.gate.name}] Animal forbidden to cross (by gateRFIDCheckCallBack): {rfid} {self.sideText}"
                    logging.info( info )
                    self.gate.antennaRFID.enableReading(False)
                    self.error = True                                
                    self.gate.fireEvent( DeviceEvent( "gate", self.gate, info , data=rfid ) )
                    return
            '''
             
            # Règle 1 : un animal de la liste interdite est refusé.
            if rfid in self.gate.forbiddenRFIDList:
                info = f"[RFID CHECK][{self.gate.name}] Animal forbidden to cross: {rfid} {self.sideText}"
                logging.info( info )
                self.gate.antennaRFID.enableReading(False)
                self.error = True                                
                self.gate.fireEvent( DeviceEvent( "gate", self.gate, info , data=rfid ) )
                return
            
            #[ "001043406172", "001043406139", "001043406183", "001043406146", "001043406158", "001043406195" ]
            # Règle 2 : si la liste autorisée n'est pas vide, l'animal doit y figurer.
            if len ( self.gate.rfidAllowedList ) > 0:
                if rfid not in self.gate.rfidAllowedList:
                    info = f"[RFID CHECK][{self.gate.name}] Animal not in allowed list: {rfid} {self.sideText}"
                    logging.info( info )
                    self.gate.antennaRFID.enableReading(False)
                    self.error = True                                
                    self.gate.fireEvent( DeviceEvent( "gate", self.gate, info , data=rfid ) )
                    return
            
            # the RFID was not in the forbidden list. Pass.
            # Animal accepté : on coupe l'antenne, on annonce le passage et on enregistre son poids.
            info = f"[RFID CHECK][{self.gate.name}] Animal allowed to cross: {rfid} {self.sideText}"
            logging.info( info )
            self.gate.antennaRFID.enableReading(False)
            self.done=True
            #cm = CodeMonitoring("fire event gate found rfid")
            self.gate.fireEvent( DeviceEvent( "gate", self.gate, info, data=rfid ) )
            #cm.read("step 1")
            self.gate.fireEvent( DeviceEvent ( "gate" , self.gate , f"animal weight:{rfid}:{self.gate.lastAnimalWeight}") )
            #cm.read("step 2")            
            self.gate.addScaleMeasurement( rfid, self.gate.lastAnimalWeight )
            #cm.read("step 3")
                                
            return                
               
        # Toutes les tentatives sont épuisées sans lecture exploitable : échec.
        if self.observationTime < 0:            
            self.error = True
            self.gate.antennaRFID.enableReading(False)
            info = "[RFID CHECK]["+self.gate.name+"]Checking RFID: Can't read ID of animal (or multiple ID present ?)"
            logging.info( info )
            self.gate.fireEvent( DeviceEvent( "gate", self.gate, info ) )
            return

        return



    
# -----------------------------------------------------------------------------
# CLASSE PRINCIPALE : relie le matériel, exécute les scénarios, publie les événements.
# Voir la vue d'ensemble en haut du fichier.
# -----------------------------------------------------------------------------
class Gate(object):
    '''
    A gate manage 2 doors
    '''

    # Paramètres :
    #   COM_Servo            port série des moteurs
    #   COM_Arduino          port de l'Arduino balance + LIDAR (facultatif)
    #   COM_RFID             port de l'antenne (facultatif ; sans lui, pas de contrôle d'identité)
    #   name                 nom de la gate, repris dans les logs et les événements
    #   weightFactor         facteur de correction propre à la balance de cette gate
    #   mouseAverageWeight   poids de référence d'un animal en grammes (sert aussi en mode RAT)
    #   enableLIDAR          active la sécurité LIDAR des portes
    #   lidarPinOrder        ordre des 4 capteurs dans le message reçu (voir balanceLIDARListener)
    #   gateMode             souris ou rat
    #   invertScale          inverse le signe du poids lu
    def __init__(self, COM_Servo=None, COM_Arduino=None, COM_RFID=None, name="noName gate" , weightFactor = 1.0 , mouseAverageWeight = 25, enableLIDAR = True , lidarPinOrder = None , gateMode = GateMode.MOUSE, invertScale = False ):        
        
        print('Gate init..')


        self.lock = threading.Lock()
        self.allowOverWeight = False
        self.rfidControlEnabled = False
        self.antennaRFID = None
        self.arduino = None
        
        self.COM_Servo = COM_Servo
        self.COM_RFID = COM_RFID
        self.COM_Arduino = COM_Arduino
        self.enableLIDAR = enableLIDAR
        self.lidarPinOrder = ( 0, 1, 2 , 3 )
        self.name = name
        self.currentWeight = 0
        self.forcedWeightValue = None # if this value is set, the gate will always "see" this value. For test purposes only.
        self.forcedRFIDDetection = None # if this value is set, the gate will always "see" this RFID value as a reading. For test purposes only.
        self.weightFactor = weightFactor # correction factor applied to the measurement of the balance. This value is component dependent and should be set for each gate 
        self.mouseAverageWeight = mouseAverageWeight # in grams
        self.weightList = [] # a list containing the last 10 reading of weight recorded. Last is newest
        self.lastAnimalWeight = None # the last weight recorded when the check one animal process ran
        self.scaleMeasurements = {} # a dictionary with all measurements. rfid is key and then tuple ( datetime , weight )
        self.scaleShift = 0 # this value is added to any read from the scale.
        self.order = GateOrder.NO_ORDER
        
        self.forbiddenRFIDList=[]
               
        self.rfidAllowedList = [] 
        
        # État du scénario : logicList = instructions, logicCursor = instruction courante,
        # logicProcess = tâche *Logic en cours (None s'il n'y en a pas).
        self.state = None
        self.logicList = []
        self.logicCursor = 0
        self.setLogicProcess( None ) #self.logicProcess = None        
        self.previousLogic = None
        self.previousTime = 0
        #self.lock = threading.Lock()
        self.motorManager = None
        
        self.LMTSideA = None
        self.LMTSideB = None

        self.gateRFIDCheckCallBack = None

        
        self.lastRecordedRFID = None # used to communicate which animal is getting where (to provide LMT extra info on present animals )

        self.chronoPlayLogic = datetime.now()

        print('Gate init.. step 1')

        # Connexion au matériel. Si un port ne répond pas, on libère ce qui est déjà ouvert
        # et on quitte le programme.
        try:
            self.motorManager = MotorManager( COM_Servo )
        
        except:
            print("Quit: Can't connect motors using port: " , COM_Servo )            
            self.shutdown()
            quit()
         
        print('Gate init.. step 2')
        
        # Une porte par moteur : moteur 1 pour A, moteur 2 pour B, sur le même MotorManager.
        self.doorA = Door( Ax12Motor(1, self.motorManager) , "A "+name , enableLIDAR )
        print("Door init A ended")
        self.doorB = Door( Ax12Motor(2, self.motorManager) , "B "+name , enableLIDAR )
        print("Door init B ended")                    
        
        print('Gate init.. step 3')
        
        
        if COM_Arduino!=None:
            try:
                self.arduino = ArduinoReader(COM_Arduino , "arduino " + self.name , weightFactor = self.weightFactor, invertScale = invertScale )
            except:
                print("Quit: Can't connect to arduino using port: " , COM_Arduino )
                self.shutdown()
                quit()
            # L'Arduino transmettra désormais poids et LIDAR à balanceLIDARListener().
            self.arduino.addListener( self.balanceLIDARListener )
        # Tolérance de +/- 30 % autour de mouseAverageWeight (voir isWeightOfOneMouse).
        self.weightWindowFactor = 0.3
                
        self.gateMode = gateMode
        
        # Le mode fixe les positions ouverte et fermée, la vitesse et le couple des portes.
        if self.gateMode == GateMode.MOUSE:
            self.doorA.setLimits( OPENED_DOOR_POSITION_MOUSE, CLOSED_DOOR_POSITION_MOUSE )
            self.doorB.setLimits( OPENED_DOOR_POSITION_MOUSE, CLOSED_DOOR_POSITION_MOUSE )
            self.setSpeedAndTorqueLimits(DEFAULT_TORQUE_AND_SPEED_LIMIT_MOUSE, DEFAULT_TORQUE_AND_SPEED_LIMIT_MOUSE)
        
        
        # Un rat pourrait rouvrir une porte sans couple : on garde le moteur actif une fois fermée.
        if self.gateMode == GateMode.RAT:
            self.doorA.setLimits( OPENED_DOOR_POSITION_RAT, CLOSED_DOOR_POSITION_RAT )
            self.doorB.setLimits( OPENED_DOOR_POSITION_RAT, CLOSED_DOOR_POSITION_RAT )
            self.setSpeedAndTorqueLimits(DEFAULT_SPEED_LIMIT_RAT, DEFAULT_TORQUE_LIMIT_RAT)
            self.doorA.keepTorqueActiveWhileDoorAreClosed = True
            self.doorB.keepTorqueActiveWhileDoorAreClosed = True
            #self.setSpeedAndTorqueLimits( 30, 400 ) #1000
            
        
        self.stopped = False
        self.RFIDDetectionList = []        
        self.rfidControlEnabled = False
        
        # L'antenne reste éteinte tant qu'un contrôle d'identité n'est pas en cours.
        if COM_RFID != None:
            try:
                self.antennaRFID = AntennaRFID( COM_RFID )
                self.antennaRFID.addListener( self.rfidDetectionListener )
                logging.info("Adding listener for gate: " + str ( self.rfidDetectionListener ) )
                self.rfidControlEnabled= True
                self.antennaRFID.enableReading( False )
                 
            
            except:
                print("Quit: Can't connect RFID reader using port: " , COM_RFID )
                self.shutdown()
                quit()
            
                
        self.deviceListenerList = []
        
        if lidarPinOrder !=None:
            self.setLidarPinOrder(lidarPinOrder)
        
        # La gate s'écoute elle-même pour prévenir Live Mouse Tracker des passages (voir listener).
        self.addDeviceListener( self.listener )
        self.setSecurityLevel()
        
        # Démarre les deux boucles de fond : le scénario et la sécurité des portes.
        self.thread = threading.Thread( target=self.monitor , name= f"Gate Thread - {self.name}" )
        self.thread.start()
        
        self.thread2 = threading.Thread( target=self.monitor2 , name= f"Gate Thread2 - {self.name}" )
        self.thread2.start()

        time.sleep(1)
        print('Gate started. name=' + name )
        
    # Sensibilité de la sécurité LIDAR pendant la fermeture d'une porte :
    #   niveau 2 (défaut)  la porte se rouvre si ses deux LIDAR voient un obstacle ;
    #   niveau 3           un seul LIDAR suffit, conseillé quand il n'y a qu'un animal.
    def setSecurityLevel(self , securityLevel=2 ):
        
        '''        
        In the door jam logic, for each door, we have 2 lidars. One in, one outside the corridor.
        In security 2, the jam is activated (meaning the gate will not close) if the 2 lidars are detecting an obstacle.
        In security level 3, the jam is activated if any of the 2 lidars is detection an obstacle.
        
        Level 3 is recommended when you have only one animal.
        If you have a lot of animals, then level 3 may result in having animal outside the gate that can
        prevent the gate from closing because the animal is against the door.
        
        Default security level is 2.         
        '''
        
        self.securityLevel = securityLevel
        self.doorA.securityLevel = securityLevel
        self.doorB.securityLevel = securityLevel
        
    # ATTENTION : sans effet actuellement. Cet attribut n'est lu nulle part, CheckAnimalIdLogic
    # utilise directement la constante NB_OBSERVATION_RFID.
    def setNbObservationRFID(self, nbObservationRFID = NB_OBSERVATION_RFID ):
        self.nbObservationRFID = nbObservationRFID
        
        
        
    # ATTENTION : sans effet actuellement. Le code qui appelle ce callback est en commentaire
    # dans CheckAnimalIdLogic.process().
    def setGateRFIDCheckCallBack(self , gateRFIDCheckCallBack ):
        self.gateRFIDCheckCallBack = gateRFIDCheckCallBack

        
    def setLastAnimalWeight(self , weight ):
        self.lastAnimalWeight = weight
    
    # Historique des pesées : pour chaque RFID, une liste de couples (date, poids).
    def addScaleMeasurement( self, rfid, weight ):
        if rfid not in self.scaleMeasurements:
            self.scaleMeasurements[rfid] = []
        self.scaleMeasurements[rfid].append( ( datetime.now() , weight ) )

    # Décale les positions ouverte et fermée par rapport aux valeurs par défaut du mode.
    # Les deux setLimits du début, en valeurs RAT, sont sans effet : ils sont écrasés à la fin.
    def setLimitsOffset(self , openOffset=None, closeOffset=None ):
        # to close less the gate, set the closeOffset to a negative value 
        
        self.doorA.setLimits( OPENED_DOOR_POSITION_RAT, CLOSED_DOOR_POSITION_RAT )
        self.doorB.setLimits( OPENED_DOOR_POSITION_RAT, CLOSED_DOOR_POSITION_RAT )
        
        open = None
        close = None
        if self.gateMode == GateMode.MOUSE:
            open = OPENED_DOOR_POSITION_MOUSE
            close = CLOSED_DOOR_POSITION_MOUSE
        if self.gateMode == GateMode.RAT:
            open = OPENED_DOOR_POSITION_RAT
            close = CLOSED_DOOR_POSITION_RAT
        
        if openOffset != None:
            open+=openOffset
        if closeOffset != None:
            close+=closeOffset
            
        #OPENED_DOOR_POSITION_MOUSE = 110
        #CLOSED_DOOR_POSITION_MOUSE = 290

        self.doorA.setLimits( open, close )
        self.doorB.setLimits( open, close )


    # Quand un animal est accepté, prévient les Live Mouse Tracker de chaque côté : l'animal
    # entre dans la zone d'arrivée et sort de l'autre. Sans setLMTSideA/B, ne fait rien.
    def listener(self , event ):
        
        '''
        if "Animal allowed to cross" in event.description:
            
            print ( "LISTENER reading: " + str ( event ) )
            rfid = event.data
            if self.getOrder() == GateOrder.ALLOW_SINGLE_A_TO_B:
                
                if self.LMTSideA != None:
                    self.LMT_sendRFIDInfoForArea( self.LMTSideA.ip , rfid , False ) # The animal is leaving the setup on A side

                if self.LMTSideB != None:
                    self.LMT_sendRFIDInfoForArea( self.LMTSideB.ip , rfid , True ) # The animal is coming in the setup on B side

            if self.getOrder() == GateOrder.ALLOW_SINGLE_B_TO_A:
                
                if self.LMTSideA != None:
                    self.LMT_sendRFIDInfoForArea( self.LMTSideA.ip, rfid , True ) # The animal is coming in the setup on A side

                if self.LMTSideB != None:
                    self.LMT_sendRFIDInfoForArea( self.LMTSideB.ip, rfid , False ) # The animal is leaving the setup on B side
        '''
        if "Animal allowed to cross" in event.description:
            rfid = event.data
            #2023-12-14 19:03:16.431: [RFID CHECK][collab gate A] Animal allowed to cross: 001043763393 TO SIDE B
            
            if "TO SIDE A" in event.description:
                
                if self.LMTSideA != None:
                    self.LMT_sendRFIDInfoForArea( self.LMTSideA.ip, rfid , True ) # The animal is coming in the setup on A side

                if self.LMTSideB != None:
                    self.LMT_sendRFIDInfoForArea( self.LMTSideB.ip, rfid , False ) # The animal is leaving the setup on B side
            
            if "TO SIDE B" in event.description:
                if self.LMTSideA != None:
                    self.LMT_sendRFIDInfoForArea( self.LMTSideA.ip , rfid , False ) # The animal is leaving the setup on A side

                if self.LMTSideB != None:
                    self.LMT_sendRFIDInfoForArea( self.LMTSideB.ip , rfid , True ) # The animal is coming in the setup on B side

            
            
        
                
    def setLMTSideA(self , lmtSideA ):
        self.LMTSideA = lmtSideA
    
    def setLMTSideB(self , lmtSideB ):
        self.LMTSideB = lmtSideB
             
    def alarmListener(self , event ):
        
        logging.info( event )        
                    
    # Si True, isWeightOfOneMouse() n'applique plus de limite haute de poids.
    def setAllowOverWeight(self , enableOverWeight ):
        self.allowOverWeight = enableOverWeight

    # Demande à Live Mouse Tracker, sur cette machine (UDP, port 8552), de suspendre ses lectures
    # RFID. L'arrêt ne dure qu'une seconde (voir ci-dessous) et cette fonction est rappelée à
    # chaque cycle de CheckAnimalIdLogic.
    def LMT_RFIDStop( self ):
        # will stop RDID reading for 1 second
        
        UDP_IP = "127.0.0.1"
        UDP_PORT = 8552
        
        logging.info( "["+ str( self.name ) + "] stopping LMT RFIDs")
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) # UDP
        sock.sendto(bytes("rfid stop " + self.name , "utf-8"), (UDP_IP, UDP_PORT))
        sock.close()


    # Prévient un Live Mouse Tracker (UDP, port 8553) qu'un animal entre ou sort de sa zone.
    # Message envoyé : " gate name: <nom> : rfid in *<rfid>*" (ou "rfid out").
    def LMT_sendRFIDInfoForArea( self, ip, rfid , enable ):
        # will send an RFID to the arena to tell which RFID has been through
        # enable > will send that the animal is entering the arena
        
        UDP_IP = ip
        UDP_PORT = 8553
        
        command = f" gate name: {self.name} : rfid"
        if enable:
            command +=" in"
        if not enable:
            command +=" out"
            
        command+=f" *{rfid}*"
        
        logging.info(f"Sending command to LMT at {ip} for RFID identity presence: {command}" )
                
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) # UDP
        sock.sendto(bytes( command  , "utf-8"), (UDP_IP, UDP_PORT))
        sock.close()

    # Remet la balance à zéro et supprime le décalage manuel scaleShift.
    # Suppose qu'un Arduino est connecté.
    def tare(self):
        logging.info( f"{self.name} taring... current weight:*{self.currentWeight}*list:*{self.weightList}*"   )
        if self.scaleShift != 0:
            logging.info( f"{self.name} taring... Scale shift removed ( set to 0 )"   )
            self.scaleShift = 0
        
        self.arduino.tare()
        
    def setScaleShift( self , scaleShift ):
        logging.info( f"{self.name} scale shift set to {scaleShift}" )        
        self.scaleShift = scaleShift

    def setLidarPinOrder(self, lidarPinOrder ):
        self.lidarPinOrder = lidarPinOrder
    
    # Appelée par ArduinoReader à chaque message reçu, avec soit un poids, soit l'état des LIDAR.
    def balanceLIDARListener( self, weight=None , lidar=None ):
        #print( "Data received by balance listener: " , weight )
        
        # Poids : applique le décalage, puis la valeur forcée s'il y en a une (tests), et conserve
        # les MAX_GATE_WEIGHT_LIST_SIZE (10) dernières mesures.
        if weight!=None:            
            self.lock.acquire()
            weight += self.scaleShift
            if self.forcedWeightValue != None:
                weight = self.forcedWeightValue        
            self.weightList.append( weight )
            self.currentWeight = weight
            # check if the list is too long.
            if len( self.weightList ) > MAX_GATE_WEIGHT_LIST_SIZE:
                self.weightList.pop( 0 ) # remove first element (oldest)
            self.lock.release()
        
        # LIDAR : chaîne de 4 caractères, par exemple "0100". "0" = rien, autre valeur = obstacle.
        # lidarPinOrder donne la position dans cette chaîne, dans cet ordre :
        # (porte A extérieur, porte A intérieur, porte B intérieur, porte B extérieur).
        if lidar != None:
            #print( "lidar data:" , lidar, self.lidarPinOrder )
            if lidar[self.lidarPinOrder[0]]=="0":
                self.doorA.lidarExt=False
            else:
                self.doorA.lidarExt=True


            if lidar[self.lidarPinOrder[1]]=="0":
                self.doorA.lidarIn=False
            else:
                self.doorA.lidarIn=True


            if lidar[self.lidarPinOrder[2]]=="0":
                self.doorB.lidarIn=False
            else:
                self.doorB.lidarIn=True


            if lidar[self.lidarPinOrder[3]]=="0":
                self.doorB.lidarExt=False
            else:
                self.doorB.lidarExt=True

            
    # Les quatre méthodes suivantes simulent un poids ou un RFID, pour tester sans animal.
    def forceWeightValue(self , value ):
        logging.info( f"{self.name} Force weight value to {value}")
        self.forcedWeightValue = value
        
    def disableForcedWeightValue(self ):
        logging.info( f"{self.name} Disable forced weight")
        self.forcedWeightValue = None
        
    def forceRFIDDetection(self , value ):
        logging.info( f"{self.name} Force RFID value to {value}")
        self.forcedRFIDDetection = value
        
    def disableForcedRFIDDetection(self):
        logging.info( f"{self.name} Disabled forced RFID")
        self.forcedRFIDDetection = None
        
    def getCurrentWeight(self):        
                
        #self.lock.acquire()
        return self.currentWeight
        #self.lock.release()
        
    # Listes de contrôle lues par CheckAnimalIdLogic : RFID interdits et RFID autorisés.
    # Une liste autorisée vide signifie que tout animal non interdit peut passer.
    def setForbiddenRFIDList(self , rfidList ):    
        self.lock.acquire()            
        self.forbiddenRFIDList = rfidList
        self.lock.release()
                
    def addForbiddenRFID(self ,rfid ):        
        self.lock.acquire()
        if rfid not in self.forbiddenRFIDList:        
            self.forbiddenRFIDList.append( rfid )
        self.lock.release()

    def removeForbiddenRFID(self ,rfid ):
        self.lock.acquire()
        if rfid in self.forbiddenRFIDList:
            self.forbiddenRFIDList.remove( rfid )
        self.lock.release()
        
    def setAllowedRFIDList(self , rfidList ):    
        self.lock.acquire()            
        self.rfidAllowedList = rfidList
        self.lock.release()
                
    def addAllowedRFID(self ,rfid ):        
        self.lock.acquire()
        if rfid not in self.rfidAllowedList:        
            self.rfidAllowedList.append( rfid )
        self.lock.release()

    def removeAllowedRFID(self ,rfid ):
        self.lock.acquire()
        if rfid in self.rfidAllowedList:
            self.rfidAllowedList.remove( rfid )
        self.lock.release()

    
    # Mesure la butée de chaque porte et en déduit ses limites (voir Door.calibrate).
    def autoCalibrate(self):
        self.doorA.calibrate()
        self.doorB.calibrate()
        
    # Appelée par l'antenne à chaque puce lue. CheckAnimalIdLogic dépouille ensuite cette liste.
    def rfidDetectionListener(self, rfid ):    
        #logging.info( "GATE receive RFID info" )
        #logging.log( "RFID found in gate: " , self.name , ":" , rfid )
        #self.lock.acquire() #removed 14082025
        self.RFIDDetectionList.append( rfid )
        #self.lock.release() #removed 14082025
        #logging.info("RFID detected in gate: " + str( rfid ) )
    
    def debugCallerInfo( self ):
        caller = getframeinfo(stack()[2][0]) # 2 function before in the stack.
        return caller.filename +":"+ str( caller.lineno)
    
    # Avance d'une instruction. En fin de liste, repart au début.
    def passToNextLogic(self):
        self.logicCursor +=1
        if self.logicCursor>=len( self.logicList ):
            self.logicCursor = 0
        #logging.info( "[NEXTLOGIC DEBUG] ["+ str( self.logicCursor ).zfill(3 ) + "] " + self.getLogic() )
        #logging.info( self.debugCallerInfo() )
    
    def getLogic(self):
        if len( self.logicList ) == 0:
            return None
        return self.logicList[self.logicCursor]
    
    def setSpeedAndTorqueLimits(self, speedLimit , torqueLimit):
        self.doorA.setSpeedAndTorqueLimits( speedLimit , torqueLimit)
        self.doorB.setSpeedAndTorqueLimits( speedLimit , torqueLimit)
        
    
    def setTorqueEnabled(self, enabled ):
        self.doorA.setTorqueEnabled( enabled )
        self.doorB.setTorqueEnabled( enabled )
    
        
    # Renvoie l'indice de la ligne qui porte "label:". Un label inconnu appelle quit() : depuis le
    # thread monitor, cela arrête ce seul thread, donc le scénario, mais pas le programme.
    def getGotoLabelIndex(self, label ):
        
        for s in self.logicList:
            if label+":" in s:
                return self.logicList.index( s )
        print("Logic error: label not found : ", label )
        quit()
        
    # Vérifie à la construction d'un scénario qu'aucun label n'est défini deux fois.
    def checkLogic(self):
        # check multiple labels
        dicLabel = {}
        for logic in self.logicList:
            if ":" in logic:
                s = logic.split(":")
                if len(s) > 0:
                    label = s[0]
                    #print( label )
                    if label in dicLabel:
                        print("Error in logic. Double label: name: " , label )
                        quit()
                    dicLabel[label]=True                    
        print( "Logic control check ok." ) 

    # getErrorGoto et getGoto extraient la destination d'un ERRORGOTO ou d'un GOTO
    # et renvoient l'indice de la ligne visée.
    def getErrorGoto(self,logic):
        # find the error goto parameter in a logic string order
        li = logic.split(" ")
        for i in range( len( li ) ):
            s = li[i]
            if "ERRORGOTO" in s:
                return self.getGotoLabelIndex( li[i+1] )
    
    def getGoto(self,logic):
        # find the error goto parameter in a logic string order
        li = logic.split(" ")
        for i in range( len( li ) ):
            s = li[i]
            if "GOTO" in s:
                return self.getGotoLabelIndex( li[i+1] )        
    
    # Un seul animal si le poids est à +/- 30 % de mouseAverageWeight (17,5 à 32,5 g pour 25 g).
    # Avec allowOverWeight, seule la limite basse s'applique.
    def isWeightOfOneMouse(self , weight ):
        
        if self.allowOverWeight:
            if weight > self.mouseAverageWeight * (1-self.weightWindowFactor):
                return True
                
        if weight > self.mouseAverageWeight * (1-self.weightWindowFactor) and weight < self.mouseAverageWeight*(1+self.weightWindowFactor):
            return True
        return False
    
    # Au moins un animal : seule la limite basse compte. Sert aux passages en groupe.
    def isWeightAtLeastOneMouse(self , weight ):        
        if weight > self.mouseAverageWeight * (1-self.weightWindowFactor):
            return True
        return False
            
    def setLogicProcess(self , value ):
        #self.lock.acquire()
        self.logicProcess = value
        #self.lock.release()
        
    # Coeur du scénario, appelée à chaque cycle par monitor(). Deux cas :
    #   1. une tâche *Logic est en cours : on la fait avancer, et rien d'autre à ce cycle ;
    #   2. sinon, on interprète l'instruction courante.
    def playLogic(self):
        
        # log logic 
        
        if self.previousLogic != self.getLogic():        
            traceLogic = "[TraceLogic]["+self.name+"][" + str( self.logicCursor ).zfill(3) +"] " + str ( self.getLogic() )
            logging.info( traceLogic )
            self.fireEvent( DeviceEvent( "gate", self, traceLogic ) )
            self.previousLogic = self.getLogic()
        
        # shut down antenna if no process is active. Made by default to avoid a remaining on antenna if an order has been changed during the reading RFID process. Could be enhanced..
        if self.logicProcess == None and self.antennaRFID != None:            
            self.antennaRFID.enableReading(False)
            self.RFIDDetectionList.clear()
         
        # execute special logic processing
        
        # Cas 1 : une tâche *Logic est en cours.
        # ATTENTION : process() s'exécute avec self.lock pris, et il émet des événements. Un Lock
        # n'étant pas réentrant, un listener qui appellerait depuis ce thread une méthode prenant ce
        # verrou (setOrder, addForbiddenRFID...) bloquerait définitivement la gate.
        try:
            self.lock.acquire() # to avoid problem with a change in the logicProcess while running this piece of code
            if self.logicProcess !=None:
                #print( "Current cursor / logic: " , self.logicProcess )
                
                self.logicProcess.process()
                
                if self.logicProcess.done:     
                    #print( "LOGIC PROCESS: DONE")
                    self.logicProcess = None # this is a direct access to the logicProcess within the lock acquire           
                    self.passToNextLogic()
                
                elif self.logicProcess.error:
                    #print( "LOGIC PROCESS: ERROR")     
                    self.logicProcess = None
                    logic = self.getLogic()
                    # Sans ERRORGOTO, le curseur ne bouge pas : l'instruction sera rejouée au prochain cycle.
                    if "ERRORGOTO" in logic:
                        value = self.getErrorGoto(logic)                              
                        self.logicCursor = value
                        
                return
        except:
            #print ("The logicProcess has been changed during process")
            logging.info("CRITICAL ERROR in processing process script in gate: ")
            logging.info(traceback.format_exc())
        finally:
            self.lock.release()
        
            
            
        
        # run logic list
        
        # Cas 2 : on interprète l'instruction courante.
        # ATTENTION : l'instruction est reconnue en cherchant des mots dans le texte, et les "if" ne
        # s'excluent pas. Un message "LOG OPEN DOOR_A" écrirait le log ET ouvrirait la porte : éviter
        # ces mots-clés dans les textes de LOG. Un label comme REOPEN_A contient OPEN, mais il est
        # inoffensif seul, car l'ouverture exige aussi DOOR_A ou DOOR_B dans le texte.
        logic = self.getLogic()
        
        #print( "Current cursor / logic: " , self.logicCursor, " : " , logic )
        
        if logic == None:
            return
        
        if "SETORDER NO_ORDER" in logic:
            self.setOrder( GateOrder.NO_ORDER )            
            return
        
        # logic[3:] retire "LOG" en début de ligne. Sur une ligne avec label ("START: LOG ..."), la
        # coupure tombe au mauvais endroit, mais seul le texte du message est affecté.
        if "LOG" in logic:
            logging.info( "[Logic] " + self.name + " " + logic[3:] )            
            self.fireEvent( DeviceEvent( "gate", self, logic[3:] ) ) # todo: ajouter RFID et poids ?                        
            self.passToNextLogic()
            
        # CLOSE et OPEN donnent l'ordre au moteur et passent aussitôt à la suite.
        # C'est le "WAIT DOOR_x" suivant qui attend la fin du mouvement.
        if "CLOSE" in logic:
            if "DOOR_A" in logic:                
                self.doorA.close()
                self.passToNextLogic()
            if "DOOR_B" in logic:
                self.doorB.close()
                self.passToNextLogic()
                
        if "OPEN" in logic:
            if "DOOR_A" in logic:
                self.doorA.open()
                self.passToNextLogic()
            if "DOOR_B" in logic:
                self.doorB.open()
                self.passToNextLogic()
        
        if "TARE" in logic:
            self.tare()            
            self.passToNextLogic()
                
        # Un WAIT n'avance que si sa condition est remplie. Sinon, il est rejoué au cycle suivant.
        if "WAIT" in logic:
            if "DOOR_A" in logic:
                if self.doorA.isOrderDone():
                    self.passToNextLogic()
            if "DOOR_B" in logic:
                if self.doorB.isOrderDone():
                    self.passToNextLogic()
            if "SINGLE_ANIMAL" in logic:
                if len( self.weightList ) > 0:
                    if self.isWeightOfOneMouse( np.mean( self.weightList ) ): # use the last 10 measurement to pass
                        self.passToNextLogic()
            if "AT_LEAST_ONE_ANIMAL" in logic:
                if len( self.weightList ) > 0:
                    if self.isWeightAtLeastOneMouse( np.mean( self.weightList ) ): # use the last 10 measurement to pass
                        self.passToNextLogic()
            # Pour "WAIT 5s", l'argument finit par "s" : on lance une tâche d'attente.
            argument = logic.split()[1]
            if argument[-1]=="s":
                print("wait for logic started")
                self.setLogicProcess( WaitForSecondLogic( self, argument[:-1] ) ) #self.logicProcess = WaitForSecondLogic( self, argument[:-1] )
                
        # Ces instructions lancent une tâche *Logic, qui fera avancer le curseur (voir cas 1).
        if "CHECK_ONE_ANIMAL" in logic:
            self.setLogicProcess( CheckForOneAnimalLogic( self ) ) #self.logicProcess = CheckForOneAnimalLogic( self )
        
        if "CHECK_NO_ANIMAL" in logic:
            self.setLogicProcess( CheckNoAnimalLogic( self ) ) # self.logicProcess = CheckNoAnimalLogic( self )   
             
        if "CHECK_ANIMAL_ID_TOA" in logic:
            self.setLogicProcess( CheckAnimalIdLogic( self , "TO SIDE A") ) #self.logicProcess = CheckAnimalIdLogic( self , "TO SIDE A")
                
        if "CHECK_ANIMAL_ID_TOB" in logic:
            self.setLogicProcess( CheckAnimalIdLogic( self , "TO SIDE B") ) #self.logicProcess = CheckAnimalIdLogic( self , "TO SIDE B")
                    
        # "ERRORGOTO" contient "GOTO", d'où le second test : un ERRORGOTO ne saute qu'en cas d'échec.
        if "GOTO" in logic and not "ERRORGOTO" in logic:
            value = self.getGoto(logic)                              
            self.logicCursor = value
        
    # Boucle du scénario : un cycle toutes les 100 ms environ, jusqu'à shutdown().
    def monitor(self):
        lastBeat = 0
        try:
            while( self.stopped == False ):            
                # Battement de coeur : une ligne dans le log toutes les 5 min. Si elles s'arrêtent
                # sans message [gate_thread], ce thread est figé (bloqué), pas mort.
                if time.time() - lastBeat > 300:
                    logging.info(f"[gate_beat] {self.name} monitor vivant, logique: {self.previousLogic}")
                    lastBeat = time.time()
                time.sleep( 0.1 )       
                
                # gate logic            
                #self.lock.acquire()
                self.playLogic()
            
                #self.RFIDDetectionList.clear()
            
                # Mode test : simule la lecture d'un RFID.
                if self.forcedRFIDDetection != None:
                    if self.forcedRFIDDetection not in self.RFIDDetectionList: 
                        self.RFIDDetectionList.append( self.forcedRFIDDetection )

        except BaseException:
            # BaseException attrape aussi SystemExit (quit() dans MotorManager), sinon silencieux.
            logging.critical(f"[gate_thread] {self.name} : monitor() arrêté par une exception\n{traceback.format_exc()}")
            raise
        finally:
            if not self.stopped:
                logging.critical(f"[gate_thread] {self.name} : monitor() s'est arrêté alors que la gate tourne")
    
    # Boucle de sécurité des portes (blocage, LIDAR, re-fermeture), au plus toutes les 250 ms.
    # Elle tourne à part, si bien qu'un accès lent aux moteurs ne retarde pas le scénario.
    def monitor2(self):
        lastBeat = 0
        try:
            while( self.stopped == False ):            
                # Battement de coeur : une ligne dans le log toutes les 5 min. Si elles s'arrêtent
                # sans message [gate_thread], ce thread est figé (bloqué), pas mort.
                if time.time() - lastBeat > 300:
                    logging.info(f"[gate_beat] {self.name} monitor2 vivant, logique: {self.previousLogic}")
                    lastBeat = time.time()
                time.sleep( 0.1 )
            
                #self.lock.release()
                # security logic for doors                        
                ms = time.time()*1000.0
                if ms-self.previousTime > 250: #1000
                    chronoDoorLogic = datetime.now()
                    #logging.info("monitor : Trying to acquire")
                    #self.lock.acquire()
                    self.doorA.performLogic() 
                    self.doorB.performLogic()
                    #self.lock.release()
                    self.previousTime = ms
                    timeInDoorLogic = ( datetime.now() - chronoDoorLogic ).total_seconds()
                    #logging.info(f"time in door logic: {timeInDoorLogic} s" )
        except BaseException:
            # BaseException attrape aussi SystemExit (quit() dans MotorManager), sinon silencieux.
            logging.critical(f"[gate_thread] {self.name} : monitor2() arrêté par une exception\n{traceback.format_exc()}")
            raise
        finally:
            if not self.stopped:
                logging.critical(f"[gate_thread] {self.name} : monitor2() s'est arrêté alors que la gate tourne")
    
    def getPosition(self):
        print("Door A", self.doorA.motor.get_position() )
        print("Door B", self.doorB.motor.get_position() )
    
    # Commandes manuelles sur les deux portes, indépendantes du scénario en cours.
    def open(self):
        if self.stopped:
            logging.info("open error: The gate is in stopped state.")
            return
        
        self.doorA.open()
        self.doorB.open()
        
    def close(self):
        
        if self.stopped:
            logging.info("close error: The gate is in stopped state.")
            return

        self.doorA.close()            
        self.doorB.close()
    
    def getOrder(self):
        return self.order
    
    def checkSetOrderOptions(self, options , text ):
        for s in options:
            if s==text:
                return True
        return False 
    
    # Lance un scénario : remplace la liste d'instructions et repart de la première.
    #   order         le scénario à exécuter (GateOrder)
    #   noOrderAtEnd  si True, s'arrête après un passage au lieu de reboucler
    #                 (pris en compte par ALLOW_SINGLE_* et ONLY_ONE_ANIMAL_*)
    #   options       ["no rfid check on return"] : pas de contrôle RFID au retour
    #                 (pris en compte par ONLY_ONE_ANIMAL_*)
    # Les lignes de contrôle RFID ne sont ajoutées que si rfidControlEnabled est vrai à cet instant.
    def setOrder (self, order, noOrderAtEnd=False, options=None ):
        
        if options == None:
            options = []
        
        if self.stopped:
            logging.info("setOrder error: The gate is in stopped state.")
            return
    
        if self.antennaRFID !=None:
            self.antennaRFID.enableReading(False)

        logging.info( "Set order " + str( order ) )
        
                
        self.lock.acquire()
        
        self.logicProcess = None # protected by acquire
        self.order = order
        self.logicCursor = 0
        
        if self.order == GateOrder.NO_ORDER:            
            self.logicList= []
            
        # Habituation : portes ouvertes 5 s, fermées 5 s, et ainsi de suite
        # (passToNextLogic repart au début en fin de liste).
        if self.order == GateOrder.OPEN_CLOSE_HABITUATION:            
            self.logicList= []
            self.logicList.append( "OPEN DOOR_A" )
            self.logicList.append( "OPEN DOOR_B" )
            self.logicList.append( "WAIT 5s" )
            self.logicList.append( "CLOSE DOOR_A" )
            self.logicList.append( "CLOSE DOOR_B" )
            self.logicList.append( "WAIT 5s" )
        
        # Test de l'antenne : lit les RFID en boucle, sans bouger les portes.
        if self.order == GateOrder.TEST_RFID_GATE_MODE:
            self.logicList = []
            self.logicList.append( "START: LOG TEST_RFID_GATE_MODE STARTED" )
            self.logicList.append( "CHECK_ANIMAL_ID_TOB ERRORGOTO ERROR" )
            self.logicList.append( "LOG LOG TEST_RFID_GATE_MODE: RFID READ SUCCESS" )
            self.logicList.append( "GOTO START" )
            
            self.logicList.append( "ERROR: LOG TEST_RFID_GATE_MODE: DID NOT READ RFID" )
            self.logicList.append( "GOTO START" )
            
            
        # Passage d'un seul animal de A vers B, en boucle. Scénario de base, dont les autres
        # sont des variantes :
        #   START      B fermée, A ouverte : on attend qu'un animal entre dans le couloir (poids).
        #   ensuite    on ferme A et on confirme qu'il est seul. Sinon, retour à START et A se rouvre.
        #   RFID       on contrôle son identité. En cas de refus, EMPTYA le renvoie côté A.
        #   REOPEN_B   on ouvre B et EXITLOOP boucle jusqu'à ce que le couloir soit vide.
        #   fin        on ferme B, on revérifie le vide (sinon B se rouvre), on tare, on recommence.
        if self.order == GateOrder.ALLOW_SINGLE_A_TO_B:            
            self.logicList = []
            self.logicList.append( "START: CLOSE DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "REOPEN_A: OPEN DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )            
            self.logicList.append( "WAIT SINGLE_ANIMAL" ) # with weight
            self.logicList.append( "CLOSE DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "CHECK_ONE_ANIMAL ERRORGOTO START" ) # with weight
            if self.rfidControlEnabled:
                self.logicList.append( "CHECK_ANIMAL_ID_TOB ERRORGOTO EMPTYA" )
            self.logicList.append( "LOG ALLOW_SINGLE_A_TO_B ANIMAL ACCEPTED" )
            self.logicList.append( "REOPEN_B:OPEN DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "EXITLOOP: CHECK_NO_ANIMAL ERRORGOTO EXITLOOP" )
            self.logicList.append( "CLOSE DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO REOPEN_B" )
            self.logicList.append( "TARE BALANCE" )
            self.logicList.append( "LOG ALLOW_SINGLE_A_TO_B DONE" )
            if ( noOrderAtEnd ):
                self.logicList.append( "SETORDER NO_ORDER" )
            else:
                self.logicList.append( "GOTO START" )
                
            #subs:
            # Sous-programme atteint seulement par ERRORGOTO : le GOTO START au-dessus évite d'y tomber.
            self.logicList.append( "EMPTYA:OPEN DOOR_A" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO EMPTYA" )
            self.logicList.append( "GOTO REOPEN_A" )
            
        
        # Même scénario que ALLOW_SINGLE_A_TO_B, en inversant A et B.
        if self.order == GateOrder.ALLOW_SINGLE_B_TO_A:
            
            self.logicList = []
            self.logicList.append( "START: CLOSE DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "REOPEN_B: OPEN DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )            
            self.logicList.append( "WAIT SINGLE_ANIMAL" ) # with weight
            self.logicList.append( "CLOSE DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "CHECK_ONE_ANIMAL ERRORGOTO START" ) # with weight
            if self.rfidControlEnabled:
                self.logicList.append( "CHECK_ANIMAL_ID_TOA ERRORGOTO EMPTYB" )
            self.logicList.append( "LOG ALLOW_SINGLE_B_TO_A ANIMAL ACCEPTED" )
            self.logicList.append( "REOPEN_A:OPEN DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "EXITLOOP: CHECK_NO_ANIMAL ERRORGOTO EXITLOOP" )
            self.logicList.append( "CLOSE DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO REOPEN_A" )
            self.logicList.append( "TARE BALANCE" )
            self.logicList.append( "LOG ALLOW_SINGLE_B_TO_A DONE" )
            
            if ( noOrderAtEnd ):
                self.logicList.append( "SETORDER NO_ORDER" )
            else:
                self.logicList.append( "GOTO START" )

            #subs:
            self.logicList.append( "EMPTYB:OPEN DOOR_B" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO EMPTYB" )
            self.logicList.append( "GOTO REOPEN_B" )
            
        # Un seul animal à la fois dans la zone B. Scénario en deux temps :
        #   Aller (START à GOTO NEXT)  comme ALLOW_SINGLE_A_TO_B, mais B reste ouverte après le passage.
        #   Retour (NEXT à la fin)     A fermée, on attend un animal venant de B, on le contrôle,
        #                              il ressort par A, puis retour à START pour accepter le suivant.
        # Tant que l'animal est en B, la porte A reste fermée : aucun autre ne peut entrer.
        if self.order == GateOrder.ONLY_ONE_ANIMAL_IN_B:
            # the system waits for an animal coming from A.
            # then once the animal leave the gate in B, the gate waits for the animal to come back in A.
            
            self.logicList = []
            
            # the gate is waiting for an animal in area connected to A
            self.logicList.append( "START: CLOSE DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "REOPEN_A: OPEN DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )            
            self.logicList.append( "WAIT SINGLE_ANIMAL" ) # with weight
            self.logicList.append( "CLOSE DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "CHECK_ONE_ANIMAL ERRORGOTO START" ) # with weight
            if self.rfidControlEnabled:
                self.logicList.append( "CHECK_ANIMAL_ID_TOB ERRORGOTO EMPTYA" )
                            
            self.logicList.append( "LOG ANIMAL FREE TO GET TO SIDE B" ) # the gates to access A area is closed and the animal can only leave by B
            self.logicList.append( "REOPEN_B:OPEN DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "EXITLOOP1: CHECK_NO_ANIMAL ERRORGOTO EXITLOOP1" )
            
            '''
            if False: # close the door and reopen it immediately when animal reach side B
                self.logicList.append( "CLOSE DOOR_B" ) 
                self.logicList.append( "WAIT DOOR_B" )
            '''
            
            # Seconde vérification que le couloir est vide. B reste ouverte, elle servira au retour.
            self.logicList.append( "CHECKOUTB:CHECK_NO_ANIMAL ERRORGOTO CHECKOUTB" ) # was: CHECK_NO_ANIMAL ERRORGOTO REOPEN_B 
            #self.logicList.append( "TARE BALANCE" )
            self.logicList.append( "LOG ANIMAL IS IN SIDE B" )
            self.logicList.append( "GOTO NEXT" )
            
            #subs:            
            # Refus RFID à l'aller : l'animal ressort côté A, puis on attend à nouveau à REOPEN_A.
            self.logicList.append( "EMPTYA:OPEN DOOR_A" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO EMPTYA" )
            self.logicList.append( "GOTO REOPEN_A" )
            
            # system is waiting for animal in B area to get back to A.
            
            self.logicList.append( "NEXT:CLOSE DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "REOPEN_B2: OPEN DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )            
            self.logicList.append( "WAIT SINGLE_ANIMAL" ) # with weight
            self.logicList.append( "CLOSE DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "CHECK_ONE_ANIMAL ERRORGOTO NEXT" ) # with weight
            
            
            # Avec l'option "no rfid check on return", l'identité n'est pas contrôlée au retour.
            if self.checkSetOrderOptions( options, "no rfid check on return"):
                pass
            else:
                if self.rfidControlEnabled:
                    self.logicList.append( "CHECK_ANIMAL_ID_TOA ERRORGOTO EMPTYB" )
                
            self.logicList.append( "LOG ANIMAL FREE TO GET TO SIDE A" ) # the gates to access B area is closed and the animal can only leave by A
            self.logicList.append( "REOPEN_A2:OPEN DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "EXITLOOP2: CHECK_NO_ANIMAL ERRORGOTO EXITLOOP2" )
            
            if True:
                # close the door after the animal comes back in A
                self.logicList.append( "CLOSE DOOR_A" )
                self.logicList.append( "WAIT DOOR_A" )
                self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO REOPEN_A2" )
                self.logicList.append( "TARE BALANCE" )
            
            
            self.logicList.append( "LOG ANIMAL BACK IN SIDE A" )
            if ( noOrderAtEnd ):
                self.logicList.append( "SETORDER NO_ORDER" )
            else:
                self.logicList.append( "GOTO START" )
            
            #subs:
            # Refus RFID au retour : l'animal repart côté B. GOTO REOPEN_B repasse par la fin de la
            # phase aller, qui écrit "ANIMAL IS IN SIDE B" puis revient à NEXT.
            self.logicList.append( "EMPTYB:OPEN DOOR_B" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO EMPTYB" )
            self.logicList.append( "GOTO REOPEN_B" )
            
        # Même scénario que ONLY_ONE_ANIMAL_IN_B, en inversant A et B.
        if self.order == GateOrder.ONLY_ONE_ANIMAL_IN_A:
            # the system waits for an animal coming from B.
            # then once the animal leave the gate in A, the gate waits for the animal to come back in B.
            
            self.logicList = []
            
            # the gate is waiting for an animal in area connected to B
            self.logicList.append( "START: CLOSE DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "REOPEN_B: OPEN DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )            
            self.logicList.append( "WAIT SINGLE_ANIMAL" ) # with weight
            self.logicList.append( "CLOSE DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "CHECK_ONE_ANIMAL ERRORGOTO START" ) # with weight
            if self.rfidControlEnabled:
                self.logicList.append( "CHECK_ANIMAL_ID_TOA ERRORGOTO EMPTYB" )
                            
            self.logicList.append( "LOG ANIMAL FREE TO GET TO SIDE A" ) # the gates to access B area is closed and the animal can only leave by A
            self.logicList.append( "REOPEN_A:OPEN DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "EXITLOOP1: CHECK_NO_ANIMAL ERRORGOTO EXITLOOP1" )
            
            
            
            self.logicList.append( "CHECKOUTA:CHECK_NO_ANIMAL ERRORGOTO CHECKOUTA" ) 
            #self.logicList.append( "TARE BALANCE" )
            self.logicList.append( "LOG ANIMAL IS IN SIDE A" )
            self.logicList.append( "GOTO NEXT" )
            
            #subs:            
            self.logicList.append( "EMPTYB:OPEN DOOR_B" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO EMPTYB" )
            self.logicList.append( "GOTO REOPEN_B" )
            
            # system is waiting for animal in A area to get back to B.
            
            self.logicList.append( "NEXT:CLOSE DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "REOPEN_A2: OPEN DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )            
            self.logicList.append( "WAIT SINGLE_ANIMAL" ) # with weight
            self.logicList.append( "CLOSE DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "CHECK_ONE_ANIMAL ERRORGOTO NEXT" ) # with weight
            
            
            if self.checkSetOrderOptions( options, "no rfid check on return"):
                pass
            else:
                if self.rfidControlEnabled:
                    self.logicList.append( "CHECK_ANIMAL_ID_TOB ERRORGOTO EMPTYA" )
                
            self.logicList.append( "LOG ANIMAL FREE TO GET TO SIDE B" ) # the gates to access A area is closed and the animal can only leave by B
            self.logicList.append( "REOPEN_B2:OPEN DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "EXITLOOP2: CHECK_NO_ANIMAL ERRORGOTO EXITLOOP2" )
            
            if True:
                # close the door after the animal comes back in B
                self.logicList.append( "CLOSE DOOR_B" )
                self.logicList.append( "WAIT DOOR_B" )
                self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO REOPEN_B2" )
                self.logicList.append( "TARE BALANCE" )
            
            
            self.logicList.append( "LOG ANIMAL BACK IN SIDE B" )
            if ( noOrderAtEnd ):
                self.logicList.append( "SETORDER NO_ORDER" )
            else:
                self.logicList.append( "GOTO START" )
            
            #subs:
            self.logicList.append( "EMPTYA:OPEN DOOR_A" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO EMPTYA" )
            self.logicList.append( "GOTO REOPEN_A" )


        # Comme ALLOW_SINGLE_A_TO_B, sans contrôle d'animal unique ni RFID : un groupe peut passer.
        if self.order == GateOrder.ALLOW_MULTIPLE_A_TO_B:            
            self.logicList = []
            self.logicList.append( "START: CLOSE DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "REOPEN_A: OPEN DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )            
            self.logicList.append( "WAIT AT_LEAST_ONE_ANIMAL" )
            self.logicList.append( "CLOSE DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "REOPEN_B:OPEN DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "EXITLOOP: CHECK_NO_ANIMAL ERRORGOTO EXITLOOP" )
            self.logicList.append( "CLOSE DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO REOPEN_B" )
            self.logicList.append( "TARE BALANCE" )
            self.logicList.append( "LOG ALLOW_MULTIPLE_A_TO_B DONE" )
            self.logicList.append( "GOTO START" )
            
        # Même scénario que ALLOW_MULTIPLE_A_TO_B, en inversant A et B.
        if self.order == GateOrder.ALLOW_MULTIPLE_B_TO_A:            
            self.logicList = []
            self.logicList.append( "START: CLOSE DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "REOPEN_B: OPEN DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )            
            self.logicList.append( "WAIT AT_LEAST_ONE_ANIMAL" )
            self.logicList.append( "CLOSE DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "REOPEN_A:OPEN DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "EXITLOOP: CHECK_NO_ANIMAL ERRORGOTO EXITLOOP" )
            self.logicList.append( "CLOSE DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO REOPEN_A" )
            self.logicList.append( "TARE BALANCE" )
            self.logicList.append( "LOG ALLOW_MULTIPLE_B_TO_A DONE" )
            self.logicList.append( "GOTO START" )
        
        # Vide le couloir par la porte A, la referme, tare la balance, puis s'arrête.
        if self.order == GateOrder.EMPTY_IN_A:
            
            self.logicList = []
            self.logicList.append( "REOPEN_A:OPEN DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "EXITLOOP: CHECK_NO_ANIMAL ERRORGOTO EXITLOOP" )
            self.logicList.append( "CLOSE DOOR_A" )
            self.logicList.append( "WAIT DOOR_A" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO REOPEN_A" )
            self.logicList.append( "TARE BALANCE" )
            self.logicList.append( "LOG EMPTY IN A DONE" )
            self.logicList.append( "SETORDER NO_ORDER" )
                            
        # Vide le couloir par la porte B, la referme, tare la balance, puis s'arrête.
        if self.order == GateOrder.EMPTY_IN_B:
            
            self.logicList = []
            self.logicList.append( "REOPEN_B:OPEN DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "EXITLOOP: CHECK_NO_ANIMAL ERRORGOTO EXITLOOP" )
            self.logicList.append( "CLOSE DOOR_B" )
            self.logicList.append( "WAIT DOOR_B" )
            self.logicList.append( "CHECK_NO_ANIMAL ERRORGOTO REOPEN_B" )
            self.logicList.append( "TARE BALANCE" )
            self.logicList.append( "LOG EMPTY IN B DONE" )
            self.logicList.append( "SETORDER NO_ORDER" )
                            
        # Contrôle les labels, libère le verrou et annonce le nouveau scénario aux listeners.
        self.checkLogic()
        self.lock.release()
        self.fireEvent( DeviceEvent( "gate" , self, "setOrder" , order ) )
    
    # À False, les CHECK_ANIMAL_ID déjà en place acceptent tout animal. À True, il faut rappeler
    # setOrder() pour que le scénario contienne les contrôles.
    def setRFIDControlEnabled(self, b ):
        self.rfidControlEnabled = b
    
    # Appelle chaque listener dans le thread de l'appelant : un listener lent ralentit la gate.
    def fireEvent(self, deviceEvent ):        
        for listener in self.deviceListenerList:
            listener( deviceEvent )
    
    def addDeviceListener(self , listener ):
        self.deviceListenerList.append( listener )
        
    def removeDeviceListener(self , listener ):
        self.deviceListenerList.remove( listener )
    
    # Arrêt propre : stoppe les boucles, puis ferme antenne, Arduino et moteurs. Chaque étape est
    # protégée, pour que l'échec de l'une n'empêche pas les suivantes.
    def shutdown(self):        
        # shutsDown the gate
        
        logging.info("Stopping the gate")
        self.stopped = True
        # wait for the monitoring thread to quit
        time.sleep( 1 )
        
        try:
            if self.antennaRFID != None:
                self.antennaRFID.close()
                time.sleep(1.5) # to let the control thread finish
        except:
            logging.info("Can't shutdown RFIDs")
        
        try:    
            if self.arduino != None:
                self.arduino.close()
        except:
            logging.info("Can't shutdown Arduino")
            
        try:
            self.doorA.motor.disable_torque()
            self.doorB.motor.disable_torque()
        except:
            logging.info("Can't shutdown motors")
        
        try:            
            self.motorManager.close_port()
        except:
            logging.info("Can't shutdown motors' com port")
        
        logging.info("Gate shutdown done.")
    
            
        
        #Ax12.close_port()
