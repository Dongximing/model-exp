pipeline {
    agent {
        label 'Master'
    }

    options {
        timeout(time: 15, unit: 'MINUTES')
    }

    environment {
        VENV_PATH=".venv"
        PIP_INDEX_URL="http://mirrors.tools.huawei.com/pypi/simple"
        PIP_TRUSTED_HOST="mirrors.tools.huawei.com"
        PYPI_SERVER_URL="http://10.218.163.75:8090/"
    }
    stages {
        stage('Init') {
            steps{
                updateGitlabCommitStatus name: 'Pipeline', state: 'running'

                sh '''
                    rm -rf dist/* || true
                    python3.10 -m venv $VENV_PATH
                    $VENV_PATH/bin/pip install -r requirements.txt
                    $VENV_PATH/bin/pip install twine build
                '''
            }
        }

        stage("Build Dev Wheel") {
            when {
                expression {
                    !((env.gitlabActionType == 'MERGE' && env.gitlabMergeRequestState == 'merged'))
                }
            }
            steps {
                updateGitlabCommitStatus name: '[1] Build Dev Wheel', state: 'running'
                echo "Archiving distribution files in Jenkins"
                sh '''
                    . $VENV_PATH/bin/activate
                    python3 -m build
                '''
                archiveArtifacts artifacts: 'dist/*.whl', fingerprint: true
            }
            post {
                success {
                    updateGitlabCommitStatus name: '[1] Build Dev Wheel', state: 'success'
                }
                failure {
                    updateGitlabCommitStatus name: '[1] Build Dev Wheel', state: 'failed'
                }
                aborted {
                    updateGitlabCommitStatus name: '[1] Build Dev Wheel', state: 'canceled'
                }
            }
        }

        stage('Publish Wheel') {
            when {
                expression {
                    (env.gitlabTargetBranch == 'master' && env.gitlabActionType == 'MERGE' && env.gitlabMergeRequestState == 'merged')
                }
            }
            steps {
                updateGitlabCommitStatus name: '[1] Publish Wheel', state: 'running'
                script {
                    env.TAG_NAME = sh(script: "$VENV_PATH/bin/python -m setuptools_scm --strip-dev", returnStdout: true).trim()
                }
                withCredentials([sshUserPrivateKey(credentialsId: "s4_tag_push", keyFileVariable: "AUTH_KEY")]) {
                    sh "git tag -a ${TAG_NAME} -m \"Jenkins bumps tag to ${TAG_NAME}\""
                    sh 'GIT_SSH_COMMAND="ssh -i $AUTH_KEY"' + " git push origin ${TAG_NAME}"
                }

                echo "Publishing to internal Pypi"
                withCredentials([usernamePassword(credentialsId: 'pypi_server_upload_id', usernameVariable: 'PYPI_USERNAME', passwordVariable: 'PYPI_PASSWORD')]) {
                    sh '''
                        . $VENV_PATH/bin/activate
                        python3 -m build
                        twine upload --repository-url $PYPI_SERVER_URL dist/* -u$PYPI_USERNAME -p$PYPI_PASSWORD
                    '''
                }
            }
            post {
                success {
                    updateGitlabCommitStatus name: '[1] Publish Wheel', state: 'success'
                }
                failure {
                    updateGitlabCommitStatus name: '[1] Publish Wheel', state: 'failed'
                }
                aborted {
                    updateGitlabCommitStatus name: '[1] Publish Wheel', state: 'canceled'
                }
            }
        }
    }
    post {
        success {
            updateGitlabCommitStatus name: 'Pipeline', state: 'success'
        }
        failure {
            updateGitlabCommitStatus name: 'Pipeline', state: 'failed'
        }
        aborted {
            updateGitlabCommitStatus name: 'Pipeline', state: 'canceled'
        }
    }
}
