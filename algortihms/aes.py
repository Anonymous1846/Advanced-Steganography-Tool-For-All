from Crypto.Cipher import AES
from Crypto.Random import get_random_bytes


def encrypt(source_data,key):
    source_data_encoded = source_data.encode()
    cipher = AES.new(key,AES.MODE_GCM)
    ciphertext,tag = cipher.encrypt_and_digest(source_data_encoded)
    return ciphertext,tag


def decrypt(encrypted_data,key):
    cipher = AES.new(key,AES.MODE_GCM,encrypted_data)
    plaintext = cipher.decrypt(encrypted_data)
    return plaintext