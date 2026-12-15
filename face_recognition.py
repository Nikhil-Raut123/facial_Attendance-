import cv2
import numpy as np
import insightface


class FaceRecognition:

    def __init__(self):
        print("Loading Deep Learning face model...")

        self.app = insightface.app.FaceAnalysis(
            name="buffalo_l",
            providers=["CPUExecutionProvider"]
        )

        self.app.prepare(
            ctx_id=0,
            det_size=(640, 640)
        )

        print("Face model loaded successfully!")

    def get_faces(self, image):
        """Detect faces in an image."""
        return self.app.get(image)

    def get_embedding(self, face):
        """Get the 512-dimensional embedding of a detected face."""
        embedding = face.embedding.astype(np.float32)

        # Normalize embedding
        embedding = embedding / np.linalg.norm(embedding)

        return embedding

    def get_face_embedding(self, image):
        """Detect the first face and return its embedding."""

        faces = self.get_faces(image)

        if len(faces) == 0:
            return None

        face = faces[0]

        return self.get_embedding(face)

    @staticmethod
    def compare_embeddings(embedding1, embedding2):
        """Calculate cosine similarity between two embeddings."""

        similarity = np.dot(
            embedding1,
            embedding2
        ) / (
            np.linalg.norm(embedding1) *
            np.linalg.norm(embedding2)
        )

        return float(similarity)


if __name__ == "__main__":

    print("Testing Face Recognition module...")

    face_system = FaceRecognition()

    print("Face Recognition module is working!")