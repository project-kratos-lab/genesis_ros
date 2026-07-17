import genesis as gs
import numpy as np
from sensor_msgs.msg import Image
from genesis.utils.geom import quat_to_R, euler_to_quat
from .base_sensor import BaseSensor
from ..gs_ros_utils import create_qos_profile, get_current_timestamp
from .sensor_helper import add_sensor_noise
import multiprocessing
import queue

def _camera_publisher_worker(q, namespace, camera_types, frame_id, qos_profile_args, add_noise, noise_mean, noise_std):
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image
    import numpy as np
    from cv_bridge import CvBridge
    from builtin_interfaces.msg import Time
    
    # Re-apply the patch inside the subprocess
    _original_cv2_to_imgmsg = CvBridge.cv2_to_imgmsg
    def _patched_cv2_to_imgmsg(self, cvim, encoding="passthrough"):
        if not hasattr(self, 'cvtype_to_name') or not self.cvtype_to_name:
            self.cvtype_to_name = {}
        depth_values = {
            '8U': 0, '8S': 1, '16U': 2, '16S': 3, '32S': 4, '32F': 5, '64F': 6
        }
        for t, val in depth_values.items():
            for c in [1, 2, 3, 4]:
                self.cvtype_to_name[val + (c - 1) * 8] = f"{t}C{c}"
        if hasattr(cvim, 'ndim') and cvim.ndim == 3 and cvim.shape[2] == 4:
            if encoding in ("rgb8", "bgr8"):
                cvim = cvim[:, :, :3]
        return _original_cv2_to_imgmsg(self, cvim, encoding)
    
    CvBridge.cv2_to_imgmsg = _patched_cv2_to_imgmsg
    cv_bridge = CvBridge()
    
    from gs_ros.gs_ros_utils import create_qos_profile
    from gs_ros.sensors.sensor_helper import add_sensor_noise
    
    # Initialize rclpy in the spawned child process
    rclpy.init()
    
    node = Node(f"camera_pub_subproc_{namespace}")
    qos_profile = create_qos_profile(*qos_profile_args)
    
    publishers = {}
    for camera_type in camera_types:
        cam_topic = f"{namespace}/{camera_type}"
        publishers[camera_type] = node.create_publisher(Image, cam_topic, qos_profile)
        
    try:
        while rclpy.ok():
            try:
                # Use a timeout to regularly check rclpy.ok()
                item = q.get(timeout=0.1)
            except Exception:
                continue
                
            if item is None:
                break
                
            stamp_sec = item["stamp_sec"]
            stamp_nanosec = item["stamp_nanosec"]
            images = item["images"]
            
            stamp = Time()
            stamp.sec = stamp_sec
            stamp.nanosec = stamp_nanosec
            
            for render_type_str, rendered_image in images.items():
                if rendered_image is None:
                    continue
                
                msg = Image()
                if render_type_str == "rgb":
                    if add_noise:
                        rendered_image = add_sensor_noise(
                            rendered_image,
                            noise_mean,
                            noise_std,
                        )
                    if rendered_image.ndim == 3 and rendered_image.shape[2] == 4:
                        rendered_image = rendered_image[:, :, :3]
                    msg = cv_bridge.cv2_to_imgmsg(rendered_image, encoding="rgb8")
                    msg.header.frame_id = frame_id
                    msg.header.stamp = stamp
                    publishers["rgb"].publish(msg)
                elif render_type_str == "depth":
                    if add_noise:
                        rendered_image = add_sensor_noise(
                            rendered_image,
                            noise_mean,
                            noise_std,
                        )
                    msg = cv_bridge.cv2_to_imgmsg(rendered_image, encoding="32FC1")
                    msg.header.frame_id = frame_id
                    msg.header.stamp = stamp
                    publishers["depth"].publish(msg)
                elif render_type_str == "segmentation":
                    rendered_image = rendered_image.astype(np.int16)
                    if add_noise:
                        rendered_image = add_sensor_noise(
                            rendered_image,
                            noise_mean,
                            noise_std,
                        )
                    msg = cv_bridge.cv2_to_imgmsg(rendered_image, encoding="16SC1")
                    msg.header.frame_id = frame_id
                    msg.header.stamp = stamp
                    publishers["segmentation"].publish(msg)
                elif render_type_str == "normal":
                    if add_noise:
                        rendered_image = add_sensor_noise(
                            rendered_image,
                            noise_mean,
                            noise_std,
                        )
                    if rendered_image.ndim == 3 and rendered_image.shape[2] == 4:
                        rendered_image = rendered_image[:, :, :3]
                    msg = cv_bridge.cv2_to_imgmsg(rendered_image, encoding="rgb8")
                    msg.header.frame_id = frame_id
                    msg.header.stamp = stamp
                    publishers["normal"].publish(msg)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


class CameraSensor(BaseSensor):
    """Implementation of a ROS 2 camera sensor that renders and publishes images from the simulation."""

    def __init__(
        self,
        sensor_config,
        node,
        scene,
        namespace,
        robot,
        time_offset,
        entities_info=None,
        robot_name=None,
    ):
        super().__init__(
            sensor_config,
            node,
            scene,
            namespace,
            robot,
            time_offset,
            entities_info,
            robot_name,
        )
        self.image_queue = None
        self.publisher_process = None

    def __del__(self):
        try:
            if hasattr(self, "image_queue") and self.image_queue is not None:
                self.image_queue.put_nowait(None)
            if hasattr(self, "publisher_process") and self.publisher_process is not None:
                if self.publisher_process.is_alive():
                    self.publisher_process.join(timeout=1.0)
                    if self.publisher_process.is_alive():
                        self.publisher_process.terminate()
        except Exception:
            pass

    def add_sensor(self):
        """Create the Genesis camera object and setup the image publishing timer."""
        gs.logger.info("Camera Sensor created")

        frame_id = self.ros_options.get("frame_id", "")
        frequency = self.ros_options.get("frequency", 1.0)

        add_noise = self.sensor_config.get("add_noise", False)
        noise_mean = self.sensor_config.get("noise_mean", 0.0)
        noise_std = self.sensor_config.get("noise_std", 0.0)

        def timer_callback(image_publishers, camera_types, link, T, add_noise):
            print(f"Camera timer_callback called! scene.is_built = {self.scene.is_built}")
            if self.scene.is_built:
                assert cam._is_built, f"CAMERA with id{cam.id} not Built"
                if cam._attached_link is None:
                    cam.attach(link, T)
                cam.move_to_attach()

                req_rgb = "rgb" in camera_types
                req_depth = "depth" in camera_types
                req_seg = "segmentation" in camera_types
                req_normal = "normal" in camera_types

                render_results = cam.render(
                    rgb=req_rgb,
                    depth=req_depth,
                    segmentation=req_seg,
                    normal=req_normal,
                )

                rendered_images = {}
                if req_rgb:
                    rendered_images["rgb"] = render_results[0]
                if req_depth:
                    rendered_images["depth"] = render_results[1]
                if req_seg:
                    rendered_images["segmentation"] = render_results[2]
                if req_normal:
                    rendered_images["normal"] = render_results[3]

                stamp = get_current_timestamp(self.scene, time_offset=self.time_offset)
                payload = {
                    "stamp_sec": stamp.sec,
                    "stamp_nanosec": stamp.nanosec,
                    "images": rendered_images
                }

                try:
                    self.image_queue.put_nowait(payload)
                except queue.Full:
                    pass

        cam = gs.vis.camera.Camera(
            visualizer=self.scene.visualizer,
            model=self.sensor_config.get("model", "pinhole"),
            res=self.sensor_config.get("res", (320, 320)),
            up=self.sensor_config.get("up", (0.0, 0.0, 1.0)),
            fov=self.sensor_config.get("fov", 30),
            aperture=self.sensor_config.get("aperture", 2.8),
            focus_dist=self.sensor_config.get("focus_dist", None),
            GUI=self.sensor_config.get("gui", False),
            spp=self.sensor_config.get("spp", 256),
            denoise=self.sensor_config.get("denoise", True),
            near=self.sensor_config.get("near", 0.05),
            far=self.sensor_config.get("far", 100.0),
        )

        self.sensor_object = cam

        link_name = self.rigid_options.get("link")
        link = self.robot.get_link(link_name)
        if link is None:
            raise ValueError(f"Link '{link_name}' not found in entity robot")

        pos = self.rigid_options.get("pos_offset")
        euler = self.rigid_options.get("euler_offset")
        if pos is None or euler is None:
            raise ValueError(
                "pos_offset and euler_offset must be provided in rigid_options"
            )

        T = np.eye(4)
        T[:3, :3] = quat_to_R(euler_to_quat(np.array(euler)))
        T[:3, 3] = pos

        self.scene._visualizer._cameras.append(cam)
        qos_profile = create_qos_profile(
            self.ros_options.get("qos_history"),
            self.ros_options.get("qos_depth"),
            self.ros_options.get("qos_reliability"),
            self.ros_options.get("qos_durability"),
        )

        camera_types = self.sensor_config.get("camera_types", ["rgb"])
        qos_profile_args = (
            self.ros_options.get("qos_history"),
            self.ros_options.get("qos_depth"),
            self.ros_options.get("qos_reliability"),
            self.ros_options.get("qos_durability"),
        )

        # Setup child process and queue
        ctx = multiprocessing.get_context('spawn')
        self.image_queue = ctx.Queue(maxsize=2)
        self.publisher_process = ctx.Process(
            target=_camera_publisher_worker,
            args=(
                self.image_queue,
                self.namespace,
                camera_types,
                frame_id,
                qos_profile_args,
                add_noise,
                noise_mean,
                noise_std,
            ),
            daemon=True
        )
        self.publisher_process.start()

        # Still create dummy/registration publishers on node in parent process
        # to ensure compatibility with any ROS structure querying them
        for cam_id, camera_type in enumerate(camera_types):
            cam_topic = f"{self.namespace}/{camera_type}"
            pub = self.node.create_publisher(Image, cam_topic, qos_profile)
            self.sensor_publishers.append(pub)

        timer = self.node.create_timer(
            1 / frequency,
            lambda: timer_callback(
                self.sensor_publishers, camera_types, link, T, add_noise
            ),
        )
        setattr(self, f"{self.sensor_name}_cams_timer", timer)
        self.register_sensor(self.sensor_object, self.sensor_publishers)
        return self.sensor_object, self.sensor_publishers
