import threading

class Mythread(threading.Thread):
    def __init__(self,target=None,args=(),kwargs={}):
        super().__init__(target=target,args=args,kwargs=kwargs)
        self.stop_event = threading.Event()

    def stop(self):
        self.stop_event.set()

    



