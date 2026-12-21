{{- define "titanic.image" -}}
{{- printf "%s:%s" .Values.image.repository .Values.image.tag -}}
{{- end -}}
{{- define "titanic.dir" -}}
{{- if and .Values.persistence.enabled (not .Values.existingClaim) -}}
/models/{{ include "titanic.image" . | sha256sum | trunc 20 }}
{{- else -}}
/models
{{- end -}}
{{- end -}}
{{- define "titanic.secret" -}}
{{- default (printf "%s-api" .Release.Name) .Values.existingSecret -}}
{{- end -}}
