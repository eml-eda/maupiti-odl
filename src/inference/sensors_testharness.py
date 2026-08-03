from __future__ import print_function
from builtins import map, range, object
import serial, response, time, sys, ctypes

class ValidateError(Exception):
    """Exception raised for errors in the test results

    Attributes:
        expression -- validation expression in which the error occurred
        message -- explanation of the error
    """

    def __init__(self, expression, message):
        self.expression = expression
        self.message = message

    def __str__(self):
        return repr(self.message)

class SensorModule(object):
    def __init__(self, name="SensorModule", serialPort=None, verboseLevel = 0, firmware=None, loadFirmware=False, printPoints=True, baudrate=230400):

        self.serialPortName = serialPort
        self.serialPort = None
        self.verboseLevel = verboseLevel
        self.name = name
        self.printPoints=printPoints
        self.baudrate=baudrate

        self.run()

    def __str__(self):
        return "%s - port: %s"%(self.name,self.serialPort.port)

    def flashImage(self, comPort, firmware):
        return 1, "Not implemented"

    def run(self):

        self.serialPort = serial.Serial(port=self.serialPortName, baudrate=self.baudrate, timeout=0.1)
        self.parser = response.ResponseParser(self.serialPort, self.verboseLevel & (1 << 1))
        time.sleep(0.1)
        # Discard output after reset
        self.serialPort.flushInput()

    def config(self,interactive=0, xtal = 0,timeout=None):
        # Reset node
        self.serialPort.flushInput()

        time.sleep(0.12)
        # if after flushing we have something in the serial input buffer, this means that
        # we are not with the CLI fw
        if self.serialPort.inWaiting()!=0:
            raise ValidateError

        # Set interactive mode off
        self.sendCommand("interactive %d"%interactive)
        self.validate({'command': 'interactive', 'mode': '%04d'%interactive}, timeout=timeout)

    #Set SPI3 as interface
    def Spi3Init(self,timeout=2):
        cmd = "spi3_init"
        self.sendCommand("spi3_init")
        self.validate({'command': 'spi3_init'},timeout=timeout)

    #Set I2C as interface
    def I2CInit(self,timeout=2):
        cmd = "i2c_init"
        self.sendCommand("i2c_init")
        self.validate({'command': 'i2c_init'},timeout=timeout)

    #Set INT1 from interface
    def INT1Init(self,timeout=2):
        cmd = "int1_init"
        self.sendCommand(cmd)
        self.validate({'command': 'int1_init'},timeout=timeout)

    #Change I2C Slave address
    def SetI2CSlaveAddress(self, addr, timeout=None):
        cmd = "set_i2c_slave_address"
        self.sendCommand("set_i2c_slave_address 0x%02x"%(addr*2))
        self.validate({'command': 'set_i2c_slave_address'},timeout=timeout)

    #Turn On the power provided by GPIO
    def PowerOn(self, timeout=None):
        cmd = "sensor_on"
        self.sendCommand(cmd)
        self.validate({'command': 'sensor_on'},timeout=timeout)

    #Turn Off the power provided by GPIO
    def PowerOff(self, timeout=None):
        cmd = "sensor_off"
        self.sendCommand(cmd)
        self.validate({'command': 'sensor_off'},timeout=timeout)

    def WriteRegisters(self, start_address, list_new_registers_values, timeout=None):
        cmd = "write_registers 0x%02x {"%start_address
        if type(list_new_registers_values)==list or type(list_new_registers_values)== tuple:
            for value in list_new_registers_values:
                cmd += "%02X"%value
            cmd += "}"
        else:
            cmd += "%02X}"%list_new_registers_values
        self.sendCommand(cmd)
        self.validate({'command': 'write_registers'},timeout=None)

    def ReadRegisters(self, start_address, number_regs,timeout=None):
        self.sendCommand("read_registers 0x%02x %d"%(start_address, number_regs))
        values = self.validate({'command': 'read_registers'}, timeout=timeout)['regs_list']
        values = values.split(",")
        if number_regs==1:
            return int(values[1],16)
        else:
            regs = dict()
            value = list()
            for i in range(len(values)):
                if i%2:
                    regs[int(values[i-1],16)] = int(values[i],16)
                value=list(regs.values())
            return value

    def ReadINT1(self):
        values = self.validate({'command': 'read_dsp'}, timeout=100000)['dsp_list']
        return values

    def validate(self, expected,prev=None,rawMode=0,timeout=None):

        response = self.getResponse(prev, timeout, 0)

        if response and (not expected):
            raise ValidateError (expected, "%s , Expected None but got: %s"%(self.name,repr(response)))
        elif expected and (not response):
            raise ValidateError (expected, "%s , Expected: %s  but got None"%(self.name,repr(expected)))
        else:
            for key in expected:
                if not key in response:
                    raise ValidateError (expected,  "Did not find expected key \"" + key + "\" in response: %s"%repr(response))
                if response[key] != expected[key]:
                    raise ValidateError (expected,  "key \"" + key + "\" contains \"" + response[key] + "\" instead of expected \"" + expected[key] +"\"")
        if (self.verboseLevel == 0 and self.printPoints):
            sys.stdout.write ('.')
        return response

    def sendCommand (self, command, rawMode=0):
        commandText = command
        command = command + "\n" ##"\r\n"

        if (self.verboseLevel & 1):
            print("[%s]"%self.name, "==>", commandText)

        self.serialPort.write(command.encode('utf-8'))

    def getResponse(self, header=None, timeout=None, rawMode=0):
        try:
            while True:
                resp = self.parser.getResponse(header, timeout=timeout)
                if resp != None:
                    if 'DEBUG' in list(resp.keys()):
                        if (self.verboseLevel & 1): print("[%s]"%self.name, "<==", resp)
                    else: break
        except response.TimeoutError:
            resp = {}
        except SyntaxError:
            resp = {}

        responseText = resp

        if (self.verboseLevel):
            print("[%s]"%self.name, "<==", responseText)
        return resp

    def terminate(self, delay=1, timeout=1):
        if (self.verboseLevel and self.serialPort):
            while (self.serialPort.inWaiting() > 0):
                sys.stdout.write(self.serialPort.read(self.serialPort.inWaiting()))
        # Reset node
        try:
            self.sendCommand("StopCmd")
            time.sleep(0.2)
            while (self.serialPort.inWaiting() > 0):
                self.serialPort.read(self.serialPort.inWaiting())
            #self.validate({'command': 'StopCmd'},timeout=1)
            self.sendCommand("reboot")
        except ValidateError:
            print("termination raised exception")

        #print "closing port",self.serialPortName
        self.serialPort.close()
        time.sleep(delay)

class SerialPortEmul(object):

    def __init__(self, emul_lib):
        self.spirit_lib=ctypes.cdll.LoadLibrary(emul_lib)
        self.flushInput()

    def write(self, data):
        #print "calling submit : %s"%data
        self.spirit_lib.submit_cmd(ctypes.c_char_p(data))

    def read(self, n):
        resp = []
        for i in range(0, n):
            resp+=[ctypes.c_uint8(self.spirit_lib.get_resp()).value]
        resp = list(map(chr, resp))

        if n == 1: return resp[0]
        return resp

    def inWaiting(self):
        w=ctypes.c_uint16(self.spirit_lib.get_in_waiting()).value
        #print "calling in waiting, returning %d"%w
        return w

    def flushInput(self):
        self.read(self.inWaiting())

    def close(self):
        pass
