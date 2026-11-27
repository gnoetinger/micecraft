from dynamixel_sdk import PortHandler, PacketHandler, COMM_SUCCESS

PORT = "COM5"   # ou "COM3" sous Windows
BAUD = 57600            # baudrate par défaut des servos X
DXL_ID = 1

port = PortHandler(PORT)
packet = PacketHandler(2.0)

if not port.openPort() or not port.setBaudRate(BAUD):
    raise RuntimeError("Impossible d'ouvrir le port")

# Ping
model, res, err = packet.ping(port, DXL_ID)
if res != COMM_SUCCESS:
    print(packet.getTxRxResult(res))
else:
    print(f"Servo {DXL_ID} trouvé, modèle {model}")

# Activer le couple (adresse 64), envoyer une position (116), lire la position (132)
packet.write1ByteTxRx(port, DXL_ID, 64, 1)
packet.write4ByteTxRx(port, DXL_ID, 116, 2048)   # milieu de course, 0 à 4095
pos, _, _ = packet.read4ByteTxRx(port, DXL_ID, 132)
print("Position actuelle :", pos)

packet.write1ByteTxRx(port, DXL_ID, 64, 0)       # désactiver le couple
port.closePort()