package main

import (
	"io"
	"os"
	"sort"
	"strings"
	"text/template"
)

const (
	latestGo = "stable" // resolved by actions/setup-go to the latest Go release
	// The oldest supported release. Keep it in step with the go line in go.mod.
	previousGo = "1.25.x"
)

func main() {
	workflowLinux, err := os.OpenFile("runner-github-ubuntu-amd64.yml", os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0660)
	if err != nil {
		panic(err)
	}
	defer workflowLinux.Close()
	workflowMac, err := os.OpenFile("runner-github-macos-amd64.yml", os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0660)
	if err != nil {
		panic(err)
	}
	defer workflowMac.Close()
	workflowArm, err := os.OpenFile("runner-github-ubuntu-arm64.yml", os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0660)
	if err != nil {
		panic(err)
	}
	defer workflowArm.Close()
	workflowMacArm, err := os.OpenFile("runner-github-macos-arm64.yml", os.O_RDWR|os.O_CREATE|os.O_TRUNC, 0660)
	if err != nil {
		panic(err)
	}
	defer workflowMacArm.Close()

	err = generateWorkflow(workflowLinux, "Build and Tests on Linux/amd64", "Linux/amd64", "ubuntu-latest", map[string]bool{
		"none": false,
		"avx":  false,
		"sse":  false,
	}, true)
	if err != nil {
		panic(err)
	}
	err = generateWorkflow(workflowMac, "Build and Tests on MacOS/amd64", "MacOS/amd64", "macos-26-intel", map[string]bool{
		"none": false,
		"avx":  false,
		"sse":  false,
	}, false)
	if err != nil {
		panic(err)
	}
	err = generateWorkflow(workflowArm, "Build and Tests on Linux/arm64", "Linux/arm64", "ubuntu-24.04-arm", map[string]bool{
		"none": false,
	}, false)
	if err != nil {
		panic(err)
	}
	err = generateWorkflow(workflowMacArm, "Build and Tests on MacOS/arm64", "MacOS/arm64", "macos-latest", map[string]bool{
		"metal": false,
	}, false)
	if err != nil {
		panic(err)
	}

}

func generateWorkflow(w io.Writer, workflowName, runnerName, runsOn string, tags map[string]bool, withRace bool) error {
	tmpl, err := template.New("workflow").Funcs(template.FuncMap{
		"mapToList":       mapToList,
		"hasExperimental": hasExperimental,
	}).Parse(workflowTmpl)
	if err != nil {
		panic(err)
	}

	return tmpl.Execute(w, workflow{
		WorkflowName: workflowName,
		Jobs: []job{
			{
				JobID:     "stable-go",
				JobName:   "Build and test on latest stable Go release - " + runnerName,
				RunsOn:    runsOn,
				GoVersion: latestGo,
				Tags:      tags,
				WithRace:  withRace,
			},
			{
				JobID:     "previous-go",
				JobName:   "Build and test on previous stable Go release - " + runnerName,
				RunsOn:    runsOn,
				GoVersion: previousGo,
				Tags:      tags,
				WithRace:  withRace,
			},
		},
	})
}

func mapToList(m map[string]bool) string {
	tags := make([]string, 0, len(m))
	for tag := range m {
		tags = append(tags, tag)
	}
	sort.Strings(tags) // keep the generated files stable between runs
	return strings.Join(tags, ",")
}

func hasExperimental(m map[string]bool) bool {
	for _, ok := range m {
		if ok {
			return true
		}
	}
	return false
}
