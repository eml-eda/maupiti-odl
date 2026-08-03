from __future__ import print_function
# File:  response.py
#
# Description:
# Parse stream of data (from reading socket or serial connection) and store
# information in the form of dictionary (key-value pair).  This should make
# data more readily availabe and easier to retrieve which ultimately helps
# with writing test scripts.
#
# Author(s):   Lee Taylor
#
# History
# -------
# 14 Aug 07 - LRT created.
# 09 Jan 08 - AV modified.
#
# * Copyright 2007 by Ember Corporation.  All rights reserved.             *80*
#-------------------------------------------------------------------------------

from future import standard_library
standard_library.install_aliases()
from builtins import object
from sys import *
import string
import time

class PushException(Exception):
    def __init__(self, message):
        self.message = message

    def __str__(self):
        return repr(self.message)

class TimeoutError(Exception):
    def __init__(self, message):
        self.message = message

    def __str__(self):
        return repr(self.message)
      
class TokenIzer(object):
  def __init__(self,stream,delimiters, verbose = False):
    self.stream = stream
    self.pushedc = ''
    self.pushedtok = ''
    self.delimiters = delimiters
    self.timeout = 5
    self.startTime = time.time()
    self.verbose = verbose

  def getc(self):
    if self.pushedc != '':
      c = self.pushedc
      self.pushedc = ''
      return c
    else:
      while(time.time() - self.startTime < self.timeout):
        tmp = self.stream.read(1).decode("utf-8")
        if(tmp == ""):
          # sleep to allow other threads to run
          time.sleep(0.001)   # 1 millisecond
        else:
          """ Set the start time to the actual time: this is important to prevent a break of the reception if
          a frame is starting to be received a few ms before the end of the timeout. In this case, not updating
          the timeout the frame may be broken, and from there on no frame is recognized and the program should be reset.
          Now the timeout is considered to start from the last char received. """
          self.startTime = time.time()

          if (self.verbose):
            stdout.write(tmp)

          return tmp
      #raise Exception, "Parser: timeout while reading stream"
      raise TimeoutError("Parser: timeout while reading stream")

  def resetTimeout(self, timeout=None):
    if timeout is not None:
      self.timeout = timeout
    #reset timeout
    self.startTime = time.time()

  def pushc(self, c):
    if self.pushedc != '':
      raise PushException
    else:
      self.pushedc = c

  def getToken(self, no_white_space = True):
    
    if self.pushedtok != '':
      tok = self.pushedtok
      self.pushedtok = ''
      return tok
    else:
      while True:
        c = self.getc()
        if (c in string.whitespace) and no_white_space:
          continue
        elif c in self.delimiters:
          return c
        else:
          tok = c
          break
      while True:
        c = self.getc()
        if (c in string.whitespace) and no_white_space:
          return tok
        elif c in self.delimiters:
          self.pushc(c)
          return tok
        else:
          tok += c

  def pushToken(self, tok):
    if self.pushedtok != '':
      raise PushException
    else:
      self.pushedtok = tok

class ResponseParser(object):
  """Parses the following response grammar

  output = ignore (singleresp | multiresp) ignore

  singleresp =  '{' ignore command ignore tagvalues '}'
  command = '{(' whitespace text whitespace ')}'
  tagvalues = tagvalue ignore [tagvalues]
  tagvalue = '{' whitespace text whitespace ':' whitespace text_with_whitespace whitespace '}'

  multiresp = ignore header ignore [responses]
  header = lineend whitespace '#{' ignore command ignore tags '}'
  tags = tag ignore [tags]
  tag = '{' whitespace text whitespace '}'
  responses =  response ignore [responses]
  response = '{' ignore values '}'
  values = value ignore [values]
  value = '{' whitespace text_with_whitespace whitespace '}'

  ignore = [<em>any characters except #{}></em>]
  whitespace = [<em>one or more space, tab, newline, carriage return, etc</em>]
  text = [<em>any characters except #{}()> and whitespace</em>]
  text_with_whitespace = [<em>any characters including whitespace except #{}()></em>]
  lineend = [<em>newline or carriage return</em>]
  """

  fulldelimiters = ['{','}','#',':','(',')','>','!','[',']']
  nonignore = ['#','{','}','>','!']
  nontext = ['#','{','}','(',')','>']
  terminators = ['}','>']


  def __init__(self, stream, verbose = False):
    self.toker = TokenIzer(stream, self.fulldelimiters, verbose)

  def skipTo(self, delims):
    while True:
      tok = self.toker.getToken()
      if tok in delims:
        self.toker.pushToken(tok)
        return tok

  def getTo(self, delims):
    stuff = ""
    while True:
      tok = self.toker.getToken()
      if tok in delims:
        self.toker.pushToken(tok)
        return stuff.strip()
      else:
        stuff += tok + ' '

  def match(self, what):
    """confirms the next delim is in the given set, else raises SyntaxError"""
    tok = self.toker.getToken()
    if tok in what:
      return tok
    else:
      raise SyntaxError

  def getCommand(self):
    self.match('{')
    self.match('(')
    command = self.toker.getToken()
    self.match(')')
    self.match('}')
    return command


  def getTagValue(self):
    self.match('{')
    tag = self.toker.getToken()
    self.match(':')
    val = self.getTo(self.terminators)
    self.match('}')
    return (tag,val)

  def getTag(self):
    self.match('{')
    tag = self.toker.getToken()
    self.match('}')
    return tag

  def getValue(self):
    self.match('{')
    val = self.getTo(self.terminators)
    self.match('}')
    return val

  def getSingle(self):
    resp = {}
    self.match('{')
    self.skipTo(self.nonignore)
    resp['command'] = self.getCommand()
    tok = self.skipTo(self.nonignore)
    while not (tok in self.terminators):
      tagval = self.getTagValue()
      resp[tagval[0]]=tagval[1]
      tok = self.skipTo(self.nonignore)
    self.match('}')
    return resp

  def getSingleDbg(self):
    resp = {}
    self.match('!')
    self.match('[')
    resp['DEBUG'] = self.toker.getToken(no_white_space=False)
    tok = self.match(']')
    return resp

  def getMultiHeader(self):
    head = {}
    self.match('#')
    self.match('{')
    self.skipTo(self.nonignore)
    head['command'] = self.getCommand()
    tok = self.skipTo(self.nonignore)
    head['tags'] = []
    while not (tok in self.terminators):
      head['tags'].append(self.getTag())
      tok = self.skipTo(self.nonignore)
    self.match('}')
    return head

  def getMultiResp(self, header):
    tag = 0
    tags = header['tags']
    resp = header
    self.match('{')
    tok = self.skipTo(self.nonignore)
    while not (tok in self.terminators):
      resp[tags[tag]]=self.getValue()
      tag += 1
      tok = self.skipTo(self.nonignore)
    self.match('}')
    return resp

  def getResponse(self, header=None, timeout=None):
    # reset timeout in the tokenizer
    self.toker.resetTimeout(timeout)
    if header:
      tok = self.skipTo(self.nonignore)
      if tok == '>':
        return None
      return self.getMultiResp(header)
    else:
      tok = self.skipTo(self.nonignore)

      # allow a single leading prompt to be skipped
      if tok == '>':
        self.match('>')
        tok = self.skipTo(self.nonignore)

      if tok == '#':
        header=self.getMultiHeader()
        return self.getMultiResp(header)
      elif tok == '{':
        return self.getSingle()
      elif tok == '!':
        return self.getSingleDbg()
      else:
        return None


if __name__ == "__main__":   # run unit-tests
  testString = """
    {{(setchannel)} Setting Channel and calibrating (as needed)...{status:00}}
    {{(getchannel)} Channel is set to {channel:18}}
    >
    {{(setchannel)} {status:00}}
    {{(getchannel)} {channel:18}}
    >
    #{{(rx)} {length} {payload} {lqi} {rssi} {gain} {framestatus}}
    {{12} {000102030405060708090A0B0C0D0E0F1011} {02} {9E} {00} {4000}}
    {{12} {11100f0e0d0c0b0a09080706050403020100} {01} {95} {01} {4567}}
    >
    {{(setmemb)} Address {addr:20000000} now contains: {data:42}}
    >
    #{{(getmemb)} Addresses 0x20000000 - 0x20000003 contain: {addr} {data}}
    {[{20000000}] = {42}}
    {[{20000001}] = {43}}
    {[{20000002}] = {44}}
    >

    The rest of the test duplicates the above, but it also adds in a lot of cruft
    to test and make sure that ignored data is parsed correctly
    Now adding lots
    of cruft {everywher{(setchannel)} Setting Channel and calibrating (as needed)...{status:00}blah}
    {{
    (getchannel)} Channel is s
    et to {channel:
    18}}
    >
    blah {{(setchannel)}
     {status:00}}
    {{(getchannel)} {channel:18}  blah}
    >  stuff
    #{blah{(rx)} {length} {payload} {lqi} {rssi} {gain} {framestatus}}
    {{12} abc {000102030405060708090A0B0C0D0E0F1011} def {02} foo {9E} bar {00} {4000}}
    {{12} {11100f0e0d0c0b0a09080706050403020100} {01} {95} {01}baz  {4567} bump}
    >
    {{(setmemb)} Address {addr:20000000} now contains: {data:42}}
    >
    #{{(getmemb)} Ad
    dresses 0x200
    00000 - 0x20000003 contai
    n: {addr} la la la la la {data}
    }
    {
    [{20000000}] = {42}
    }
    {[{20000001}] =

    {43}}
    {[{20000002}] = {44}}
    >
  """
  import io
  stream = io.StringIO(testString)
  parser = ResponseParser(stream)

  ValidateException = "Validation Error"


  def validate(expected, prev=None):
    response = parser.getResponse(prev)
    if response and (not expected):
      print("Expected None but got: ", response)
      raise ValidateException
    if expected and (not response):
      if not response:
        print()
        print("Expected: ", expected, " but got None")
        raise ValidateException
      else:
        for key in expected:
          if not key in response:
            print()
            print("Did not find expected key \"" + key + "\" in response: ", response)
            raise ValidateException
          if response[key] != expected[key]:
            print()
            print("key \"" + key + "\" contains \"" + response[key] + "\" instead of expected \"" + expected[key] + "\"")
            raise ValidateException
    print('.', end=' ')
    return response

  try:
    validate({'command':'setchannel','status':'00'})
    validate({'command':'getchannel','channel':'18'})
    validate({'command':'setchannel','status':'00'})
    validate({'command':'getchannel','channel':'18'})
    prev = validate({'command':'rx','length':'12','payload':'000102030405060708090A0B0C0D0E0F1011','lqi':'02','rssi':'9E','gain':'00','framestatus':'4000'})
    prev = validate({'command':'rx','length':'12','payload':'11100f0e0d0c0b0a09080706050403020100','lqi':'01','rssi':'95','gain':'01','framestatus':'4567'}, prev)
    validate(None,prev)
    validate({'command':'setmemb','addr':'20000000','data':'42'})
    prev = validate({'command':'getmemb','addr':'20000000','data':'42'})
    prev = validate({'command':'getmemb','addr':'20000001','data':'43'}, prev)
    prev = validate({'command':'getmemb','addr':'20000002','data':'44'}, prev)
    validate(None,prev)
    # repeats the above tests again, but with the more aggressive cruft to ignore
    validate({'command':'setchannel','status':'00'})
    validate({'command':'getchannel','channel':'18'})
    validate({'command':'setchannel','status':'00'})
    validate({'command':'getchannel','channel':'18'})
    prev = validate({'command':'rx','length':'12','payload':'000102030405060708090A0B0C0D0E0F1011','lqi':'02','rssi':'9E','gain':'00','framestatus':'4000'})
    prev = validate({'command':'rx','length':'12','payload':'11100f0e0d0c0b0a09080706050403020100','lqi':'01','rssi':'95','gain':'01','framestatus':'4567'}, prev)
    validate(None,prev)
    validate({'command':'setmemb','addr':'20000000','data':'42'})
    prev = validate({'command':'getmemb','addr':'20000000','data':'42'})
    prev = validate({'command':'getmemb','addr':'20000001','data':'43'}, prev)
    prev = validate({'command':'getmemb','addr':'20000002','data':'44'}, prev)
    validate(None,prev)
    print()
    print("PASSED!")
  except ValidateException:
    print("FAILED!!")

