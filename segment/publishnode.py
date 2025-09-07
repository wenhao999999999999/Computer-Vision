import rospy
from std_msgs.msg import String
from std_msgs.msg import Float32MultiArray

'''
create a publisher node
'''

# class PublisherNode():

#     def __init__(self,name):
#         super().__init__(name)
#         self.pub = rospy.Publisher('location',Float32MultiArray,queue_size=10)
#         self.timer = self.create_timer(0.5)

def publisher(data_list):
    pub = rospy.Publisher('location',Float32MultiArray,queue_size=10)
    pun = rospy.timer
    rospy.init_node('data_list',anonymous=True)
    # rate = rospy.Rate(5) # 5hz
    if not rospy.is_shutdown():
        introduct_str = "the location is:"
        rospy.loginfo(introduct_str)
        pub.publish(data_list)