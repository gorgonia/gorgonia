package main

type ci struct {
	Workflows         []workflow
	StableGoVersion   string
	PreviousGoVersion string
}

type workflow struct {
	WorkflowName string
	WorkflowFile string
	Jobs         []job
}

type job struct {
	JobID     string          //stable-go
	JobName   string          //Build and test on latest stable Go release
	RunsOn    string          //ubuntu-latest
	GoVersion string          //stable
	Tags      map[string]bool // none:false, avx:true, sse:true
	WithRace  bool            // false
}

const workflowTmpl = `## DO NOT EDIT - This file is generated
on: [pull_request]
name: {{ .WorkflowName }}
env:
  GOPROXY: "https://proxy.golang.org"
jobs:
{{- range .Jobs }}{{ template "Job" . }}{{ end }}

{{- define "Job" }}
  {{ .JobID }}:
    name: {{ .JobName }} 
    env:
      GOVERSION: '{{ .GoVersion }}'
    strategy:
      matrix:
        experimental: [false]
        tags: [{{ mapToList .Tags }}]
{{- if hasExperimental .Tags }}
        include:
{{- range $tag,$experimental := .Tags}}
{{- if $experimental }}  
          - tags: {{ $tag }}
            experimental: true
{{- end}}
{{- end}}
{{- end}}
    runs-on: "{{ .RunsOn }}"
    continue-on-error: ${{"{{"}} matrix.experimental {{"}}"}}
    steps:
    - name: Checkout
      uses: actions/checkout@v7
    # Also caches the Go build and module caches, keyed on go.sum
    - name: Install Go
      uses: actions/setup-go@v7
      with:
        go-version: ${{"{{"}} env.GOVERSION {{"}}"}}
    - name: Build without tags (all plateforms)
      if: matrix.tags == 'none'
      run: |
        GOARCH=arm GOOS=linux go build . 
        GOARCH=amd64 GOOS=linux go build .
        GOARCH=amd64 GOOS=darwin go build .
    - name: Test without tags
      if: matrix.tags == 'none'
      run: |
        go test {{if .WithRace}}-race{{end}} -timeout 30m . ./internal/...
        go test -tags=noasm ./internal/...
    - name: Build with tag 
      if: matrix.tags != 'none'
      run: |
        go build -tags=${{"{{"}} matrix.tags {{"}}"}}
    - name: Test with tag
      if: matrix.tags != 'none'
      run: |
        go test {{if .WithRace}}-race{{end}} -timeout 30m -tags=${{"{{"}} matrix.tags {{"}}"}} . ./internal/...
{{- end }}
`
