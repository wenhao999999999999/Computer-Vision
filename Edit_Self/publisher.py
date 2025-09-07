import rclpy
from std_msgs.msg import Float32MultiArray
from std_msgs.msg import Int32MultiArray
import time
import queue
import numpy as np

# from pkg_camera.msg import FloatList

location_queue = queue.Queue() # create a queue used to connect publish-node and main()

def publish_location():
    rclpy.init()
    node = rclpy.create_node('bl_core_node')
    publisher = node.create_publisher(Int32MultiArray, 'topic_pineapple', 10)

    while rclpy.ok():
        # node.get_logger().info('Publishing : %s' % msg.data)        
        try:
            location_msg = location_queue.get(timeout=1)  # get (x,y,z) from queue

            publisher.publish(location_msg)
        except queue.Empty:
            pass

        time.sleep(0.01)

    node.destroy_node()
    rclpy.shutdown()


__all__ = ["location_queue"]

