"""The maker's Python API for Kinova arms (Kortex API 2.8.0), copied into the engine (see SOURCE.txt and LICENSE).

Not a driver: no robot type names it. It imports nothing here; the Kinova driver imports what it needs from
``kortex_api`` inside its connect, so the engine starts without protobuf installed. The message modules under
``kortex_api/autogen/messages/`` were generated again from the maker's .proto files for protobuf 6.33.
"""
