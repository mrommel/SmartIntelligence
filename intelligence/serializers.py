from rest_framework import serializers

class DocumentSerializer(serializers.Serializer):
    document_id = serializers.IntegerField()

class QueryDocumentsSerializer(serializers.Serializer):
    project_id = serializers.IntegerField()
    query = serializers.CharField(max_length=200)